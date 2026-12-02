"""Audio-free test-side checks of two submissions A (reference) and B (candidate) on seen circuits.

1. Pair consistency (test-only laps): exact-footage test<->test pairs (pairs_same.csv: frame t of a <-> frame
   t + offset of b) see the same stretch of the same lap, so their trajectories should agree on the overlap. Each
   row's trajectory = knots (0, .25T .. .75T, T) -> (fs, six path points projected onto the map, fe), linear between.
   Along-track |pos_a(t) - pos_b(t + offset/50)| in metres, averaged over 9 times across the overlap, per pair.
   Pairs with an exact-footage (train label) or anchored clip are left out. Lower is better; B - A per pair,
   CI by bootstrap over chains (pairs in a chain are not independent).
2. Reference error (train-touching laps): |fs - ref|, |fe - ref| in metres against the 638 exact-footage labels and
   the anchored rows, for any rows files given with ROWS (e.g. the two A1 test.parquet): pre-copy accuracy.
Usage: python -I analysis/sess_testside.py <data_dir> <a1_frames.npz> <pairs_same.csv> <exact.csv> <anchor_rows.csv>
         <sub_A.csv> <sub_B.csv>   env ROWS='nameA=path:nameB=path' (csv or parquet, clip_id + track/fs/fe)
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from a1_hmm import load_maps  # noqa: E402
from submission import PATH_COLS  # noqa: E402

DATA, FR, PAIRS, EXACT, ANCH, SA, SB = sys.argv[1:8]
DATA = Path(DATA)
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
maps = load_maps(DATA)
z = np.load(FR)
nfr = dict(zip(z["clip_ids"], z["n_frames"]))
ex = set(pd.read_csv(EXACT).clip_id)
an = pd.read_csv(ANCH).set_index("clip_id")
skip = ex | set(an.index)


def traj(r, T):
    """(knot times, knot positions in m, unwrapped from fs, lap length)."""
    fr, xy, L = maps[r.track]
    fs, fe = float(r.fraction_start), float(r.fraction_end)
    span = (fe - fs) % 1.0
    d = np.linspace(-0.3 * span - 0.002, span * 1.3 + 0.002, 3000)
    cand = np.mod(fs + d, 1.0)
    cx = np.c_[np.interp(cand, fr, xy[:, 0]), np.interp(cand, fr, xy[:, 1])]
    p = r[PATH_COLS].to_numpy(float).reshape(6, 2)
    dk = np.array([d[np.argmin(((cx - q) ** 2).sum(1))] for q in p])
    kd = np.maximum.accumulate(np.clip(np.r_[0.0, dk, span], 0, span))
    return np.r_[0.0, QS, 1.0] * T, (fs + kd) * L, L


def pair_err(sub):
    pp = pd.read_csv(PAIRS)
    pp = pp[pp.clip_a.isin(sub.index) & pp.clip_b.isin(sub.index) & ~pp.clip_a.isin(skip) & ~pp.clip_b.isin(skip)]
    out = {}
    for a, b, o in zip(pp.clip_a, pp.clip_b, pp.offset):
        ra, rb = sub.loc[a], sub.loc[b]
        if ra.track != rb.track or ra.track not in maps:
            continue
        Ta, Tb = nfr[a] / 50.0, nfr[b] / 50.0
        lo, hi = max(0.0, -o / 50.0), min(Ta, Tb - o / 50.0)
        if hi - lo < 0.5:
            continue
        ta, pa, L = traj(ra, Ta)
        tb, pb, _ = traj(rb, Tb)
        t = np.linspace(lo, hi, 9)
        dd = np.interp(t, ta, pa) - np.interp(t + o / 50.0, tb, pb)
        dd = (dd + L / 2) % L - L / 2
        out[(a, b)] = np.abs(dd).mean()
    return pd.Series(out)


sa = pd.read_csv(SA).set_index("clip_id")
sb = pd.read_csv(SB).set_index("clip_id")
ea, eb = pair_err(sa), pair_err(sb)
k = ea.index.intersection(eb.index)
ea, eb = ea[k], eb[k]
# chains for the bootstrap: connected components of the pairs
adj = defaultdict(set)
for a, b in k:
    adj[a].add(b); adj[b].add(a)
comp, n = {}, 0
for s in adj:
    if s in comp:
        continue
    st = [s]; comp[s] = n
    while st:
        u = st.pop()
        for v in adj[u]:
            if v not in comp:
                comp[v] = n; st.append(v)
    n += 1
g = np.array([comp[a] for a, _ in k])
diff = (eb - ea).to_numpy()
cs = pd.Series(diff).groupby(g).agg(["sum", "size"])
rng = np.random.default_rng(0)
bs = []
for _ in range(2000):
    i = rng.integers(0, len(cs), len(cs))
    bs.append(cs["sum"].to_numpy()[i].sum() / cs["size"].to_numpy()[i].sum())
moved = (sa.loc[[a for a, _ in k]].fraction_start.to_numpy() != sb.loc[[a for a, _ in k]].fraction_start.to_numpy())
print(f"pair consistency on test-only laps: {len(k)} pairs in {n} chains; mean |d| A {ea.mean():.2f} m, B {eb.mean():.2f} m; "
      f"median A {ea.median():.2f} B {eb.median():.2f}; B - A mean {diff.mean():+.3f} m, CI95 [{np.quantile(bs, .025):+.3f}, "
      f"{np.quantile(bs, .975):+.3f}]; pairs with B better {np.mean(diff < -1e-6):.3f}, worse {np.mean(diff > 1e-6):.3f}")
ch = np.abs(diff) > 1e-6
if ch.any():
    print(f"  on the {ch.sum()} pairs that changed: A {ea[ch].mean():.2f} m, B {eb[ch].mean():.2f} m")

# reference errors on train-touching clips
ref = pd.concat([pd.read_csv(EXACT).set_index("clip_id")[["track", "fraction_start", "fraction_end"]].assign(src="exact"),
                 an.assign(track=sa.track.reindex(an.index))[["track", "fraction_start", "fraction_end"]].assign(src="anchor")])
specs = [("subA", SA), ("subB", SB)] + [tuple(s.split("=", 1)) for s in os.environ.get("ROWS", "").split(":") if s]
for name, p in specs:
    d = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
    d = d.set_index("clip_id") if "clip_id" in d.columns else d
    d = d.reindex(ref.index)
    ok = d.track == ref.track
    for src in ("exact", "anchor"):
        m = ok & (ref.src == src)
        L = ref.track[m].map(lambda t: maps[t][2])
        es = (((d.fraction_start[m] - ref.fraction_start[m] + 0.5) % 1 - 0.5) * L).abs()
        ee = (((d.fraction_end[m] - ref.fraction_end[m] + 0.5) % 1 - 0.5) * L).abs()
        print(f"  {name:>10} vs {src:6} n {m.sum():4d}: |start| median {es.median():.2f} m mean {es.mean():.2f}; "
              f"|end| median {ee.median():.2f} mean {ee.mean():.2f}")
