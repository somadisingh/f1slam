"""Path points from other laps' telemetry timing (no audio), given predicted ends.
Used as extra path-point features by the bagged stacker arm (src/end_stack.py, env DONOR).
usage: python -I src/donor_path.py <data> <rows.csv> <oof|ho|test> <out.csv> NPROC
  rows = src/path_audio.py output (pa/oof.csv, pa/ho.csv, pa/test.csv)
For each clip: donors = train clips of the same track covering [fs, fe] (oof: other fold, not holdout, other lap;
ho: any non-holdout clip; test: any train clip), one per lap. Donor relative-time profile between fs and fe gives the
fraction at q*T; per-point median over laps -> fd0..5. fv0..5 = the rows' own points projected on the map.
Output: clip_id, track, n_don, fv0..5, fd0..5 (unwrapped fractions)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import track_csv  # noqa: E402
D = Path(sys.argv[1])
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
ROWS, KIND, OUT, NP = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
tr = pd.read_csv(D / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
tr["fold"] = fo.fold.reindex(tr.index); tr["lap"] = fo.lap_id.reindex(tr.index).astype(str)
rows = pd.read_csv(ROWS).set_index("clip_id")
if "track" not in rows:
    rows["track"] = tr.track.reindex(rows.index)
DUR = rows["duration_s"] if "duration_s" in rows else None
TEL = {}


def mp(t):
    m = pd.read_csv(track_csv(D, t)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 20001)
    return fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)]


def proj(fd, xyd, p, fs, fe):
    w = fe - fs
    base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 3000); c = np.mod(base, 1)
    cx = np.c_[np.interp(c, fd, xyd[:, 0]), np.interp(c, fd, xyd[:, 1])]
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])


def work(t):
    fd, xyd = mp(t)
    C = {}
    for c, x in TEL[t].groupby("clip_id"):
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi); tt = x.t_s.to_numpy()
        k = np.r_[True, np.diff(u) > 0]; C[c] = (u[k], tt[k])
    meta = tr.loc[[c for c in C if c in tr.index]]
    rr = rows[rows.track == t]
    out = []
    for c, r in rr.iterrows():
        fs = r.fraction_start; fe = fs + (r.fraction_end - fs) % 1
        if KIND == "oof":
            m = meta[(meta.fold != tr.at[c, "fold"]) & (meta.fold != -1) & (meta.lap != tr.at[c, "lap"])]
        elif KIND == "ho":
            m = meta[(meta.fold != -1)]
        else:
            m = meta
        rel = {}
        for d, lap in zip(m.index, m.lap):
            if lap in rel:
                continue
            du, dt = C[d]
            sh = np.floor(fs - du[0])
            for _ in range(2):
                a, b = fs - sh, fe - sh
                if a >= du[0] and b <= du[-1]:
                    break
                sh += 1
            else:
                continue
            if a < du[0] or b > du[-1]:
                continue
            ta, tb = np.interp([a, b], du, dt)
            if tb - ta <= 0:
                continue
            fg = np.linspace(a, b, 400); tg = np.interp(fg, du, dt)
            rel[lap] = np.interp(QS, (tg - ta) / (tb - ta), fg) + sh
        xy6 = r[[f"{a}{k}" for k in range(1, 7) for a in "xy"]].to_numpy(float).reshape(6, 2)
        fv = proj(fd, xyd, xy6, fs, fe)
        A = np.array(list(rel.values())) if len(rel) >= 3 else np.full((3, 6), np.nan)
        fdn = np.median(A, 0); fq = np.subtract(*np.percentile(A, [75, 25], 0))
        out.append(dict(clip_id=c, track=t, n_don=len(rel), **{f"fv{i}": fv[i] for i in range(6)}, **{f"fd{i}": fdn[i] for i in range(6)},
                        **{f"fq{i}": fq[i] for i in range(6)}))
    print(t, len(out), flush=True)
    return pd.DataFrame(out)


if __name__ == "__main__":
    te = pd.read_csv(D / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
    te["track"] = tr.track.reindex(te.clip_id).to_numpy()
    TEL.update({t: g for t, g in te.groupby("track")}); del te
    ts = [t for t in sorted(rows.track.dropna().unique()) if t in TEL]
    with Pool(NP) as p:
        d = pd.concat(p.map(work, ts))
    d.to_csv(OUT, index=False, float_format="%.7f")
    print("wrote", OUT, len(d), "with donors", d.fd0.notna().sum())
