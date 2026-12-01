"""Submission gate (PLAN section 4): est-LB = (20 x seen track-weighted + 3 x unseen simulated) / 23, candidate vs base.

Seen part: per-clip scores of two A1 runs (eval_oof.csv), holdout scored here from holdout.parquet (a logged look).
Unseen part: per-clip simulation scores (sim_per_*.parquet from src/pseudo_refine.py); the holdout share of the
unseen part = the simulated clips whose laps are in the frozen holdout (fold = -1).
CI: 2,000 bootstrap resamples of laps (splits/folds.csv lap_id), seen and unseen resampled jointly.
Usage: env/bin/python -u -I src/gate.py <data_dir> <base_a1_dir> <cand_a1_dir> <base_sim_glob> <cand_sim_glob>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a1_hmm import load_maps  # noqa: E402
from geo_match import QS  # noqa: E402
from metric import score  # noqa: E402
from submission import TRACKS  # noqa: E402

DATA, BA, CA = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BS, CS = sys.argv[4], sys.argv[5]
folds = pd.read_csv("splits/folds.csv").set_index("clip_id")
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")


def holdout_per(d):
    p = pd.read_parquet(d / "holdout.parquet")
    maps = load_maps(DATA)
    L = {t: maps[t][2] for t in TRACKS}
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tp = {}
    for cid, g in tel[tel.clip_id.isin(p.index)].groupby("clip_id"):
        full = g[["x_m", "y_m"]].to_numpy()
        T = tr.at[cid, "duration_s"]
        tp[cid] = (np.c_[np.interp(QS * T, g.t_s, full[:, 0]), np.interp(QS * T, g.t_s, full[:, 1])], full)
    p["track"] = p.track.fillna("none")
    for col in ["fraction_start", "fraction_end"] + [f"{a}{j}" for j in range(1, 7) for a in "xy"]:
        p[col] = p[col].fillna(0.0)
    return score(p, tr, L, tp)[1]


def sim(glob):
    return pd.concat([pd.read_parquet(f) for f in sorted(Path().glob(glob))])


def tw(per):  # track-weighted mean
    return per.groupby("track").score.mean().mean()


def est(seen_b, seen_c, un_b, un_c):
    return (20 * (tw(seen_c) - tw(seen_b)) + 3 * (tw(un_c) - tw(un_b))) / 23


def report(name, sb, sc, ub, uc, boot=True):
    d = est(sb, sc, ub, uc)
    print(f"[{name}] seen {tw(sb):.4f} -> {tw(sc):.4f} | unseen sim {tw(ub):.4f} -> {tw(uc):.4f} | "
          f"est-LB gain {d:+.4f}", flush=True)
    if not boot:
        return d
    rng = np.random.default_rng(0)
    lap = folds.lap_id
    sl, ul = lap.reindex(sb.index).to_numpy(), lap.reindex(ub.index).to_numpy()
    laps = np.unique(np.r_[sl, ul])
    si = pd.Series(np.arange(len(sb))).groupby(sl).apply(list).to_dict()
    ui = pd.Series(np.arange(len(ub))).groupby(ul).apply(list).to_dict()
    out = []
    for _ in range(2000):
        pick = rng.choice(laps, len(laps))
        a = np.concatenate([si.get(x, []) for x in pick]).astype(int)
        b = np.concatenate([ui.get(x, []) for x in pick]).astype(int)
        out.append(est(sb.iloc[a], sc.iloc[a], ub.iloc[b], uc.iloc[b]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    print(f"  lap-bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}]", flush=True)
    return d


sb = pd.read_csv(BA / "eval_oof.csv", index_col=0)
sc = pd.read_csv(CA / "eval_oof.csv", index_col=0).loc[sb.index]
ub, uc = sim(BS), sim(CS)
uc = uc.loc[ub.index]
assert len(ub) == len(uc) and (ub.track == uc.track).all()
fold_u = folds.fold.reindex(ub.index)
report("folds", sb, sc, ub[fold_u >= 0], uc[fold_u >= 0])
hb, hc = holdout_per(BA), holdout_per(CA)
report("holdout", hb, hc, ub[fold_u == -1], uc[fold_u == -1], boot=False)
