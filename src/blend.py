"""Weighted blend of N submission-row tables around the first: circular mean of the fractions, mean of x1..y6.
Rows whose track differs between the tables keep the first table's values. Equal weights unless given.
The final submission (v5r) is the equal 3-way blend of the stacker+shape test rows of the v5n, lap-vote and bagged arms.
usage: python -I src/blend.py <out.csv> <a.csv>[:w] <b.csv>[:w] ..."""
import sys
import numpy as np, pandas as pd
out = sys.argv[1]; specs = [s.rsplit(":", 1) if ":" in s.rsplit("/", 1)[-1] else (s, "1") for s in sys.argv[2:]]
T = [pd.read_csv(f).set_index("clip_id") for f, _ in specs]; W = np.array([float(w) for _, w in specs]); W = W / W.sum()
a = T[0]; T = [a] + [t.reindex(a.index) for t in T[1:]]; o = a.copy()
same = np.all([(t.track == a.track).to_numpy() for t in T], axis=0)
for c in ["fraction_start", "fraction_end"]:
    d = sum(w * (((t[c] - a[c] + 0.5) % 1) - 0.5) for w, t in zip(W, T))
    o[c] = np.where(same, (a[c] + d) % 1, a[c])
for k in range(1, 7):
    for c in (f"x{k}", f"y{k}"):
        o[c] = np.where(same, sum(w * t[c] for w, t in zip(W, T)), a[c])
print(out, "rows", len(o), "track differs", int((~same).sum()))
o.reset_index().to_csv(out, index=False)
