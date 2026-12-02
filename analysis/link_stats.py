"""How much would test<->test linking add? Components of the same-footage graph (pairs_same.csv), placed on one
timeline by BFS offsets; per test clip: chain size, chain span vs own length, train member present, unseen flag;
plus offset consistency (|composed offset - direct offset| over non-tree edges).
Usage: env/bin/python -I analysis/link_stats.py work/overlap work/openset/openset_test.csv
"""
import sys
from collections import defaultdict, deque

import numpy as np
import pandas as pd

D, OS = sys.argv[1], sys.argv[2]
p = pd.read_csv(f"{D}/pairs_same.csv")
cl = pd.read_csv(f"{D}/clips.csv").set_index("clip_id")
print("pairs", len(p), "cols", p.columns.tolist())
adj = defaultdict(list)
for a, b, o in zip(p.clip_a, p.clip_b, p.offset):  # frame t of a <-> frame t + o of b
    adj[a].append((b, o)); adj[b].append((a, -o))
pos, comp = {}, {}
for s in adj:
    if s in pos:
        continue
    pos[s], comp[s] = 0, s
    q = deque([s])
    while q:
        x = q.popleft()
        for y, o in adj[x]:
            if y not in pos:
                pos[y] = pos[x] - o  # root frame of y's frame 0: pos[x] + (frame of x matching y's 0) = pos[x] - o
                comp[y] = s
                q.append(y)
bad = np.array([abs((pos[a] - o) - pos[b]) for a, b, o in zip(p.clip_a, p.clip_b, p.offset)])
print(f"offset consistency: median {np.median(bad):.1f} frames, p99 {np.percentile(bad, 99):.1f}, >5: {(bad > 5).mean():.4f}")
c = pd.DataFrame(dict(comp=pd.Series(comp), pos=pd.Series(pos)))
c["n"] = cl.n_frames.reindex(c.index).values
c["split"] = cl.split.reindex(c.index).values
c["end"] = c.pos + c.n
g = c.groupby("comp").agg(size=("n", "size"), lo=("pos", "min"), hi=("end", "max"), ntrain=("split", lambda s: (s == 0).sum()))
c = c.join(g, on="comp")
c["span_ratio"] = (c.hi - c.lo) / c.n
un = pd.read_csv(OS).set_index("clip_id").unseen
test = cl[cl.split == 1].index
t = c.reindex(test)
t["linked"] = t["size"].notna()
t["unseen"] = un.reindex(test).fillna(False).values
for name, m in (("all", slice(None)), ("seen", ~t.unseen), ("unseen", t.unseen)):
    x = t[m]
    lk = x[x.linked]
    print(f"[{name}] test {len(x)}, linked {x.linked.mean():.3f}, with train member {(lk.ntrain > 0).sum()}, "
          f"test-only chains {(lk.ntrain == 0).sum()}; chain size median {lk['size'].median():.0f}; "
          f"span/own median {lk.span_ratio.median():.2f} p75 {lk.span_ratio.quantile(.75):.2f}")
