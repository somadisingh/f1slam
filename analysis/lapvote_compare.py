"""Paired OOF comparison of two A1 eval files (eval_oof.csv from a1_hmm / chain_a1): pooled and track-weighted
score delta with a lap bootstrap, track accuracy, error medians, per-track deltas.
usage: python -I analysis/lapvote_compare.py <folds.csv> <base_eval.csv> <cand_eval.csv> [clips.csv: restrict to these]
"""
import sys

import numpy as np
import pandas as pd

fo = pd.read_csv(sys.argv[1]).set_index("clip_id")
a = pd.read_csv(sys.argv[2], index_col=0)
b = pd.read_csv(sys.argv[3], index_col=0)
ix = a.index.intersection(b.index)
if len(sys.argv) > 4:
    ix = ix.intersection(pd.read_csv(sys.argv[4]).clip_id)
a, b = a.loc[ix], b.loc[ix]
trk = fo.track.reindex(ix)
d = pd.DataFrame({"track": trk, "lap": trk + ":" + fo.lap_id.reindex(ix).astype(str), "a": a.score, "b": b.score})
tw = lambda x: x.groupby(x.track).apply(lambda g: (g.b - g.a).mean()).mean()  # noqa: E731
print(f"{sys.argv[3]}\n  {len(ix)} clips; pooled {a.score.mean():.4f} -> {b.score.mean():.4f} "
      f"(delta {b.score.mean() - a.score.mean():+.4f}); track-weighted delta {tw(d):+.4f}")
grp = {k: g for k, g in d.groupby("lap")}
laps = np.array(list(grp))
rng = np.random.default_rng(0)
bs = [tw(pd.concat([grp[x] for x in rng.choice(laps, len(laps))])) for _ in range(200)]
print(f"  lap-bootstrap 95% (track-weighted) [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
print(f"  track acc {a.ok.mean():.4f} -> {b.ok.mean():.4f}; clips changed track {int((a.track != b.track).sum())}; "
      f"better/worse by > 0.01: {int((d.b - d.a > .01).sum())}/{int((d.a - d.b > .01).sum())}")
ok = a.ok & b.ok
for c in ("e_start", "e_span", "e_path"):
    print(f"  {c} median (both correct) {a[c][ok].median():.3f} -> {b[c][ok].median():.3f}")
pt = d.groupby("track").agg(n=("a", "size"), base=("a", "mean"), cand=("b", "mean"))
pt["delta"] = pt.cand - pt.base
print(pt.round(4).sort_values("delta").to_string())
