"""Can each unseen circuit's yaw lag be picked from test-time data alone?

Imports src/drive_match.py (MODE=none, so only its setup runs) and sweeps YAW_LAG without editing it.
Per pool (two sim triples, unseen test): stitch once, then for every lag rebuild drive_match.YAW and refit the
components. Statistics, per circuit:
  truth (sim only): telemetry heading-rate vs yaw-model correlation peak lag; drive-pipeline score and signed
                    start error of in-component clips (true circuit placement) at each lag.
  truth-free:       S1 = drive fit log-likelihood per yaw sample at the best offset/scale (summed over components);
                    S2 = correlation of yaw with map curvature x audio speed after placement;
                    S3 = cross-correlation peak lag between |yaw| and minus the audio speed (corner apex = speed min).
Usage: env/bin/python -u -I analysis/lag_sel.py <data> <bundle> <speed_dir> <out_dir>
(out_dir needs yaw.npz from an earlier drive_match run, else the yaw model is retrained.)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["MODE"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import drive_match as dm  # noqa: E402

LAGS = np.round(np.arange(-0.05, 0.3001, 0.025), 3)
ALAGS = np.round(np.arange(-1.5, 0.0001, 0.05), 3)
OUT = dm.OUT
fg, yaw_g = dm.fg, dm.yaw_g


def set_lag(lag):
    dm.YAW = {c: (fg["t"][fg["offsets"][i]:fg["offsets"][i + 1]] - lag, yaw_g[fg["offsets"][i]:fg["offsets"][i + 1]])
              for i, c in enumerate(fg["clip_ids"])}


def placed_corr(ids, pp, s0, fit, ch):
    """corr(yaw, kappa(pos) v) and LL per sample over the component, at the component's placement."""
    ll_, o, a = fit[ch]
    k = dm.KM[ch]
    Y, P = [], []
    for c, pi in zip(ids, pp - s0):
        if c not in dm.YAW:
            continue
        t, y = dm.YAW[c]
        tt, D, v = dm.dist_fn(c)
        vt = np.interp(t, (np.arange(len(v)) + 0.5) * 0.02, v)
        b = np.round((o + a * (pi + np.interp(t, tt, D))) / dm.DS).astype(int) % len(k)  # same binning as fit_component
        Y.append(y.astype(np.float64)); P.append(k[b] * vt)
    Y, P = np.concatenate(Y), np.concatenate(P)
    return np.corrcoef(Y, P)[0, 1], len(Y)


def apex_lag(ids):
    """S3: lag maximising corr(|yaw|(t), -v(t - lag)) pooled over clips (z-scored per clip)."""
    out = []
    for lag in ALAGS:
        A, B = [], []
        for c in ids:
            if c not in dm.YAW or c not in dm.SPD:
                continue
            t, y = dm.YAW[c]
            v = dm.SPD[c]
            vt = np.interp(t - lag, (np.arange(len(v)) + 0.5) * 0.02, v)
            if len(y) < 10 or vt.std() < 1e-3:
                continue
            ay = np.abs(y); A.append((ay - ay.mean()) / (ay.std() + 1e-9)); B.append(-(vt - vt.mean()) / vt.std())
        out.append(np.corrcoef(np.concatenate(A), np.concatenate(B))[0, 1])
    return np.array(out)


def tel_lag(ids):
    tel = pd.read_csv(dm.DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
    tel = tel[tel.clip_id.isin(set(ids))]
    H = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))) for c, g in tel.groupby("clip_id")}
    res = {}
    for lag in LAGS:
        set_lag(lag)
        per = {}
        for c in ids:
            if c not in H or c not in dm.YAW:
                continue
            t, y = dm.YAW[c]
            tt, hh = H[c]
            h = (np.interp(t + 0.1, tt, hh) - np.interp(t - 0.1, tt, hh)) / 0.2
            per.setdefault(dm.tr.at[c, "track"], []).append((y, h))
        res[lag] = {k: np.corrcoef(np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))[0, 1]
                    for k, v in per.items()}
    return pd.DataFrame(res).T


def sweep(ids_all, cands, truth=None, fixed_choice=None):
    ids_sp = [c for c in ids_all if c in dm.SPD and c in dm.geo]
    set_lag(0.15)
    lab, p = dm.stitch(ids_sp)
    comps = {}
    for k, c in enumerate(ids_sp):
        comps.setdefault(lab[k], []).append(k)
    comps = {cm: m for cm, m in comps.items() if len(m) >= dm.MINC}
    # circuit per component: truth (sim) or the drive choice at lag 0.15 (test)
    choice = {}
    for cm, mem in comps.items():
        ids = [ids_sp[k] for k in mem]
        if truth is not None:
            choice[cm] = pd.Series(truth.reindex(ids).track).mode().iloc[0]
        else:
            fit, _, _ = dm.fit_component(ids, p[mem], cands)
            choice[cm] = max(fit, key=lambda c: fit[c][0])
    rows_out, scores = [], []
    if truth is not None:
        tel = pd.read_csv(dm.DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
        tel = tel[tel.clip_id.isin(set(ids_sp))]
        tp = {}
        for cid, g in tel.groupby("clip_id"):
            full = g[["x_m", "y_m"]].to_numpy()
            T = dm.tr.at[cid, "duration_s"]
            tp[cid] = (np.c_[np.interp(dm.QS * T, g.t_s, full[:, 0]), np.interp(dm.QS * T, g.t_s, full[:, 1])], full)
    for lag in LAGS:
        set_lag(lag)
        rows = {}
        for cm, mem in comps.items():
            ids = [ids_sp[k] for k in mem]
            fit, s, s0 = dm.fit_component(ids, p[mem], [choice[cm]])
            ch = choice[cm]
            r, n = placed_corr(ids, p[mem], s0, fit, ch)
            rows_out.append(dict(lag=lag, comp=cm, track=ch, n_clip=len(ids), n_s=n, ll=fit[ch][0], corr=r,
                                 scale=fit[ch][2]))
            if truth is not None:
                rows.update(dm.place(ids, p[mem], ch, fit, s0))
        if truth is not None:
            pred = dm.to_df(rows)
            _, per = dm.score(pred, dm.tr, dm.L, tp)
            sgn = []
            for cid, rr in pred.iterrows():
                Lc = dm.L[rr.track]
                d = ((rr.fraction_start - dm.tr.at[cid, "fraction_start"] + 0.5) % 1 - 0.5) * Lc
                sgn.append(d)
            per["e_signed"] = pd.Series(sgn, index=pred.index).reindex(per.index)
            g = per.groupby("track").agg(score=("score", "mean"), e_signed=("e_signed", "median"),
                                         e_start=("e_start", "median"))
            g["lag"] = lag
            scores.append(g.reset_index())
        print(f"  lag {lag:+.3f} done", flush=True)
    d = pd.DataFrame(rows_out)
    tot = d.groupby(["track", "lag"]).agg(ll=("ll", "sum"), n_s=("n_s", "sum"), n_clip=("n_clip", "sum"))
    tot["ll_ps"] = tot.ll / tot.n_s
    tot["corr_w"] = d.assign(w=d["corr"] * d["n_s"]).groupby(["track", "lag"]).w.sum() / tot.n_s
    tot = tot.reset_index()
    # S3 per circuit
    s3 = []
    for ch in sorted(set(choice.values())):
        ids = [ids_sp[k] for cm, mem in comps.items() if choice[cm] == ch for k in mem]
        set_lag(0.0)
        s3.append(pd.DataFrame(dict(track=ch, lag=LAGS, apex=apex_lag(ids))))
    tot = tot.merge(pd.concat(s3), on=["track", "lag"], how="left")
    if scores:
        tot = tot.merge(pd.concat(scores), on=["track", "lag"], how="left")
    return d, tot


def report(tot, tag):
    print(f"== {tag}", flush=True)
    cols = [c for c in ["ll_ps", "corr_w", "apex", "score", "e_signed", "e_start"] if c in tot]
    for tk, g in tot.groupby("track"):
        g = g.set_index("lag")
        best = {c: g[c].idxmax() for c in ["ll_ps", "corr_w", "apex", "score"] if c in g}
        if "e_signed" in g:
            best["e0"] = g.e_signed.abs().idxmin()
        print(f"-- {tk}: argmax {best}", flush=True)
        print(g[cols].round(4).to_string(), flush=True)


if __name__ == "__main__" and os.environ.get("APEX_ONLY") == "1":
    set_lag(0.0)
    groups = [(f"sim{gi}", [c for c in dm.E["clip_ids"] if c in dm.tr.index and dm.tr.at[c, "track"] in tri])
              for gi, tri in enumerate(dm.TRIPLES)]
    dt = pd.read_csv(os.environ["DRIVE_TEST"]).set_index("clip_id").track  # so take the drive test circuits
    rows = []
    for tag, ids in groups:
        for tk in sorted({dm.tr.at[c, "track"] for c in ids}):
            rows.append(pd.Series(apex_lag([c for c in ids if dm.tr.at[c, "track"] == tk]), index=ALAGS, name=tk))
    for tk in dm.UNSEEN:
        rows.append(pd.Series(apex_lag(list(dt[dt == tk].index)), index=ALAGS, name=tk))
    A = pd.concat(rows, axis=1)
    A.to_csv(OUT / "apex.csv")
    print(A.round(4).to_string(), flush=True)
    print("argmax", A.idxmax().to_dict(), flush=True)
    sys.exit(0)

if __name__ == "__main__":
    res = []
    for gi, tri in enumerate(dm.TRIPLES):
        ids = [c for c in dm.E["clip_ids"] if c in dm.tr.index and dm.tr.at[c, "track"] in tri]
        tl = tel_lag(ids)
        tl.to_csv(OUT / f"tel_lag_{gi}.csv")
        print(f"== telemetry yaw corr by lag, triple {gi}\n{tl.round(4).to_string()}\n argmax {tl.idxmax().to_dict()}",
              flush=True)
        d, tot = sweep(ids, list(tri), truth=dm.tr)
        d.to_csv(OUT / f"comp_sim{gi}.csv", index=False)
        tot.to_csv(OUT / f"lag_sim{gi}.csv", index=False)
        report(tot, f"sim triple {gi}")
    ids = [c for c, s in zip(dm.E["clip_ids"], dm.E["split"]) if s == 1]
    d, tot = sweep(ids, dm.UNSEEN)
    d.to_csv(OUT / "comp_test.csv", index=False)
    tot.to_csv(OUT / "lag_test.csv", index=False)
    report(tot, "unseen test")
