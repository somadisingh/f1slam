"""Seen circuits: does blending A1's span with the audio span help? A1 OOF (a1_oof_predictions_v2.csv, folds 0-4)
vs audio fold-OOF driven distance (oof_folds.csv from src/audio_speed.py folds). Span only; start and path kept.
  span_w = w * A1 span + (1 - w) * K * D_audio,  K = 0.995
Score = track-weighted mean of src/metric.clip_scores with e_span recomputed; lap bootstrap (group_id) for the delta.
Usage: python -I analysis/audio_seen_blend.py <data_dir> <a1_oof.csv> <audio oof_folds.csv> <folds.csv>
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import clip_scores  # noqa: E402

DATA = Path(sys.argv[1])
A = pd.read_csv(sys.argv[2])
O = pd.read_csv(sys.argv[3]).set_index("clip_id")
F = pd.read_csv(sys.argv[4]).set_index("clip_id")
K = 0.995
L = {}
for f in glob.glob(str(DATA / "tracks" / "*.csv")):
    t = pd.read_csv(f)
    L[t.track.iloc[0]] = float(np.hypot(np.diff(t.x_m), np.diff(t.y_m)).sum())
A = A[A.clip_id.isin(O.index)].copy()
A["L"] = A.true_track.map(L)
A["ok"] = A.track == A.true_track
A["span_true"] = ((A.true_fraction_end - A.true_fraction_start) % 1) * A.L
A["span_a1"] = ((A.fraction_end - A.fraction_start) % 1) * A.L
A["span_au"] = K * O.dist_audio.reindex(A.clip_id).values
A["grp"] = F.group_id.reindex(A.clip_id).values
print(f"{len(A)} clips, track ok {A.ok.mean():.4f}; |e_span| median A1 {(A.span_a1 - A.span_true).abs().median():.2f} m, "
      f"audio {(A.span_au - A.span_true).abs().median():.2f} m; corr of errors "
      f"{np.corrcoef(A.span_a1 - A.span_true, A.span_au - A.span_true)[0, 1]:.3f}")


def score_w(w):
    esp = (w * A.span_a1 + (1 - w) * A.span_au - A.span_true).abs()
    s, _ = clip_scores(A.ok.values, A.e_start.values, esp.values, A.e_path.values)
    return np.asarray(s, float)


base, _ = clip_scores(A.ok.values, A.e_start.values, A.e_span.values, A.e_path.values)
base = np.asarray(base, float)
tw = lambda s: pd.Series(s, index=A.index).groupby(A.true_track).mean().mean()  # noqa: E731
print(f"A1 as-is score {tw(base):.4f} (file score col {A.groupby('true_track').score.mean().mean():.4f}); "
      f"w=1 recomputed {tw(score_w(1.0)):.4f}")
res = {w: tw(score_w(w)) for w in np.round(np.arange(0, 1.01, 0.1), 2)}
for w, s in res.items():
    print(f"  w={w:.1f}  score {s:.4f}  delta {s - res[1.0]:+.4f}")
wb = max(res, key=res.get)
d = score_w(wb) - score_w(1.0)
rng = np.random.default_rng(0)
g = A.grp.values
ug = np.unique(g)
idx = {u: np.flatnonzero(g == u) for u in ug}
bs = []
for _ in range(500):
    pick = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
    bs.append(pd.Series(d[pick]).groupby(A.true_track.values[pick]).mean().mean())
print(f"best w={wb:.1f}: delta {tw(d):+.4f}, lap-bootstrap 95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
