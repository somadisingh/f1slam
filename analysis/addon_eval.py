"""Paired evaluation of stacker / post-processing variants on the seen OOF folds or the holdout (add-on gates).

usage: python -I analysis/addon_eval.py <data> <oof|ho> <out_dir> name=rows.csv [name=rows.csv ...]
  The first name is the base. Each rows.csv has clip_id, track, fraction_start, fraction_end, x1..y6 (end_stack
  OOF_OUT / HO_OUT tables, or path_shape_tel.py APPLY_OUT tables; extra columns are ignored; "track" may be missing,
  then it is taken from train.csv). Every file is re-scored with src/metric.py from the rows alone (same truth and
  scoring as end_stack: points at q * duration_s), per-clip scores go to <out_dir>/perclip_<name>_<set>.csv.
  Prints track-weighted score, delta vs base, paired lap-bootstrap 95 % CI of the delta (1000 draws, clip laps
  resampled, track-weighted mean over tracks as end_stack), est-LB = delta * 20/23, per-fold deltas (oof).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import score  # noqa: E402
from submission import track_csv  # noqa: E402
from speed_from_map import resample  # noqa: E402

DATA, SET, OUTD = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
ARMS = [a.split("=", 1) for a in sys.argv[4:]]
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
L = {t: resample(DATA, t)[1] for t in sorted(tr.track.unique())}
OUTD.mkdir(parents=True, exist_ok=True)
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])


def true_paths(ids):
    tp = {}
    for cid, x in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
        T = x.t_s.iloc[-1]
        tp[cid] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
    return tp


S = {}
for name, f in ARMS:
    r = pd.read_csv(f).set_index("clip_id")
    if "track" not in r:
        r["track"] = tr.track.reindex(r.index)
    r = r[r.track.isin(L)]
    if not S:
        ids = r.index
    r = r.reindex(ids)
    _, o = score(r[["track", "fraction_start", "fraction_end"] + COLS], tr.loc[ids], L, true_paths(ids))
    o = o.copy()
    o.index = ids
    S[name] = o
    o.to_csv(OUTD / f"perclip_{name}_{SET}.csv")
base = ARMS[0][0]
lap = fo.reindex(ids).lap_id.astype(str).to_numpy()
fold = fo.reindex(ids).fold.to_numpy()
trk = S[base].track.to_numpy()


def tw(v):
    return pd.Series(v).groupby(trk).mean().mean()


rng = np.random.default_rng(0)
laps = pd.Series(np.arange(len(ids))).groupby(lap).apply(lambda s: s.to_numpy())
lapk = list(laps.index)
draws = [np.concatenate([laps[k] for k in rng.choice(lapk, len(lapk))]) for _ in range(1000)]
print(f"{SET}: {len(ids)} clips, track-weighted score; base = {base}")
for name, _ in ARMS:
    sc = S[name].score.to_numpy()
    d = sc - S[base].score.to_numpy()
    line = f"  {name:22s} {tw(sc):.5f}  s_start {tw(S[name].s_start.to_numpy()):.4f} s_span {tw(S[name].s_span.to_numpy()):.4f} s_path {tw(S[name].s_path.to_numpy()):.4f}"
    if name != base:
        bs = []
        for ix in draws:
            tt = trk[ix]
            bs.append(pd.Series(d[ix]).groupby(tt).mean().mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        dl = tw(sc) - tw(S[base].score.to_numpy())
        line += f"  delta {dl:+.5f} CI [{lo:+.5f}, {hi:+.5f}]  est-LB {dl * 20 / 23:+.5f}"
        if SET == "oof":
            pf = pd.Series(d).groupby(fold).mean().round(5).to_dict()
            line += f"  folds {pf}"
    print(line)
