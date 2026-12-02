"""Day-1 correctness checks from the Codex review (docs/codex_review.md), CPU only, read-only.

A. Path timing: the gate / A1 / chain place the true six points at q * duration_s; end_stack and path_audio (holdout)
   use q * (last t_s + 0.02). Do the two agree on train clips, and what does a disagreement cost in s_path? Also the
   test duration sources: A1 uses n_frames / 50, end_stack uses (len(audio speed) - 1) * 0.02.
B. Speed-profile leak: a1_hmm.speed_profiles (5 m bins, median speed per bin) uses all train telemetry, held-out laps
   included. How far does each fold's profile move when its laps (and the holdout laps) are left out?
C. frame_align "top K laps": the database holds one surface per train clip, so overlapping clips of one lap can take
   several of the top K. For positions on a 10 m grid, how many database clips cover each (position, lap)?

usage: python -I analysis/day1_checks.py <data> <a1_frames.npz> <test_speed.npz>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from a1_hmm import load_maps  # noqa: E402
from metric import path_error  # noqa: E402

DATA, FRAMES, SPT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
BIN = 5.0
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
maps = load_maps(DATA)
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps", "track_fraction"])
g = tel.groupby("clip_id", sort=False)

# ---------------- A. timing
print("== A. path timing ==")
s = pd.DataFrame({"first_t": g.t_s.first(), "last_t": g.t_s.last(), "n": g.size()})
s["dur"] = tr.duration_s.reindex(s.index)
s["d_last"] = s.last_t + 0.02 - s.dur
s["d_n"] = s.n * 0.02 - s.dur
for c in ("first_t", "d_last", "d_n"):
    q = s[c].quantile([0, .01, .5, .99, 1]).round(4).to_dict()
    print(f"  {c}: share != 0 (|x| > 1e-6): {(s[c].abs() > 1e-6).mean():.2%}; quantiles {q}")
z = np.load(FRAMES)
nfr = pd.Series(z["n_frames"], index=z["clip_ids"])
s["d_frames"] = nfr.reindex(s.index) / 50.0 - s.dur
q = s.d_frames.quantile([0, .01, .5, .99, 1]).round(4).to_dict()
print(f"  train n_frames/50 - duration_s: share != 0: {(s.d_frames.abs() > 1e-6).mean():.2%}; quantiles {q}")
sp = np.load(SPT)
off, spl = sp["offsets"], sp["split"]
la = pd.Series(np.diff(off) - 1, index=sp["clip_ids"]) * 0.02
te_ids = [c for i, c in enumerate(sp["clip_ids"]) if spl[i] == 1 and c in nfr.index]
dd = la.reindex(te_ids) - nfr.reindex(te_ids) / 50.0
print(f"  test: (len(audio)-1)*0.02 - n_frames/50 over {len(te_ids)} clips: share != 0: {(dd.abs() > 1e-6).mean():.2%}; "
      f"quantiles {dd.quantile([0, .01, .5, .99, 1]).round(4).to_dict()}")
# s_path cost of the timing difference: score points placed at the other convention against truth
mis = s.index[s.d_last.abs() > 1e-6]
print(f"  clips where last_t + 0.02 != duration_s: {len(mis)}")
if len(mis):
    rng = np.random.default_rng(0)
    pick = rng.choice(mis, min(2000, len(mis)), replace=False)
    ep = []
    for c in pick:
        x = g.get_group(c)
        t, xy = x.t_s.to_numpy(), x[["x_m", "y_m"]].to_numpy()
        a = np.c_[np.interp(QS * s.at[c, "dur"], t, xy[:, 0]), np.interp(QS * s.at[c, "dur"], t, xy[:, 1])]
        b = np.c_[np.interp(QS * (s.at[c, "last_t"] + .02), t, xy[:, 0]), np.interp(QS * (s.at[c, "last_t"] + .02), t, xy[:, 1])]
        ln = np.linalg.norm(np.diff(a, axis=0), axis=1).sum()
        ep.append(path_error(b, a, ln))
    ep = np.array(ep)
    print(f"  e_path of the other convention vs truth on {len(ep)} mismatched clips: median {np.median(ep):.5f}, "
          f"p90 {np.percentile(ep, 90):.5f} -> s_path cost median {np.median(ep) / 0.2:.4f}")

# ---------------- B. speed-profile leak
print("\n== B. speed-profile leak (a1_hmm.speed_profiles, 5 m bins) ==")
tel["track"] = tr.track.reindex(tel.clip_id).to_numpy()
tel["fold"] = fo.fold.reindex(tel.clip_id).to_numpy()


def prof(gt, L):
    nb = int(np.ceil(L / BIN))
    b = np.minimum((gt.track_fraction.to_numpy() * L / BIN).astype(int), nb - 1)
    med = pd.Series(gt.speed_mps.to_numpy()).groupby(b).median()
    return np.interp(np.arange(nb), med.index.to_numpy(), med.to_numpy())


rows = []
for t, gt in tel.groupby("track"):
    L = maps[t][2]
    full = prof(gt, L)
    for f in sorted(x for x in gt.fold.dropna().unique() if x >= 0):
        ex = prof(gt[(gt.fold != f) & (gt.fold != -1)], L)
        r = np.abs(ex / np.maximum(full, 1) - 1)
        # transit time over 100 m windows (what HMM transitions integrate)
        w = int(100 / BIN)
        tf, te_ = np.convolve(1 / np.maximum(full, 1), np.ones(w), "valid"), np.convolve(1 / np.maximum(ex, 1), np.ones(w), "valid")
        rows.append(dict(track=t, fold=f, med_rel=np.median(r), p90_rel=np.percentile(r, 90),
                         t100_rel_med=np.median(np.abs(te_ / tf - 1)), t100_rel_p90=np.percentile(np.abs(te_ / tf - 1), 90)))
B = pd.DataFrame(rows)
print(B.groupby("track")[["med_rel", "p90_rel", "t100_rel_med", "t100_rel_p90"]].mean().round(4).to_string())
print(f"  overall: per-bin |rel diff| median {B.med_rel.median():.4f}, p90 {B.p90_rel.median():.4f}; "
      f"100 m transit-time |rel diff| median {B.t100_rel_med.median():.4f}, p90 {B.t100_rel_p90.median():.4f}")

# ---------------- C. duplicate clips per lap in the frame_align database
print("\n== C. database clips per (position, lap), non-holdout train ==")
ext = pd.DataFrame({"track": tr.track, "fs": tr.fraction_start, "fe": tr.fraction_end,
                    "lap": fo.lap_id.reindex(tr.index).astype(str), "fold": fo.fold.reindex(tr.index)})
ext = ext[ext.fold != -1]
out = []
for t, e in ext.groupby("track"):
    L = maps[t][2]
    grid = np.arange(0, L, 10.0) / L
    cov = (grid[None, :] >= e.fs.to_numpy()[:, None]) & (grid[None, :] <= e.fe.to_numpy()[:, None])  # clips x positions
    lapc = pd.DataFrame(cov, index=e.lap.to_numpy()).groupby(level=0).sum()  # laps x positions: clips covering
    n_clips = lapc.sum(0).to_numpy()
    n_laps = (lapc > 0).sum(0).to_numpy()
    multi = ((lapc > 1).sum(0) / np.maximum(n_laps, 1)).to_numpy()
    ok = n_laps > 0
    out.append(dict(track=t, clips_per_lap=float(np.mean(n_clips[ok] / n_laps[ok])),
                    share_laps_multi=float(np.mean(multi[ok])), laps_med=float(np.median(n_laps[ok]))))
C = pd.DataFrame(out).set_index("track")
print(C.round(3).to_string())
print(f"  mean over tracks: clips per covering lap {C.clips_per_lap.mean():.3f}; share of covering laps with >= 2 clips "
      f"{C.share_laps_multi.mean():.3f}; median laps covering a position {C.laps_med.median():.0f}")
print("  (top-K surfaces are per clip: a lap with m covering clips gets m near-identical surfaces where they overlap)")
