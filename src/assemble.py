"""Final submission from the stacker's test csv: seen rows from the stacker (through %.6f), the exact-footage rows at
their copied labels, the unseen-circuit rows verbatim, then the lap-seam fix. With anchor rows (src/anchor_seen.py),
those replace their seen rows (exact-footage clips excepted), followed by a second seam fix.

usage: python -I src/assemble.py <data> <stacker.csv> <exact_footage_638.csv> <unseen_rows.csv> <out.csv>
           [<anchor_rows.csv> <overlap_detect.csv>]
"""
import io
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import COLS, fix_seam, validate  # noqa: E402

DATA, STACK, EXACT, UNSEEN, OUT = sys.argv[1:6]
ANCHORS, OVERLAP = (sys.argv[6], sys.argv[7]) if len(sys.argv) > 7 else (None, None)
VAL = COLS[2:]


def through(df, fmt):
    """The frame as written to csv with float format fmt and read back (the original pipeline's file hand-offs)."""
    return pd.read_csv(io.StringIO(df.to_csv(index=False, float_format=fmt)))


g = pd.read_csv(STACK).set_index("clip_id")
e = pd.read_csv(EXACT).set_index("clip_id")
u = pd.read_csv(UNSEEN).set_index("clip_id")
assert list(g.reset_index().columns) == COLS and len(e) == 638 and len(u) == 3332
assert e.index.isin(g.index).all() and u.index.isin(g.index).all() and not e.index.isin(u.index).any()
assert (g.loc[e.index, "track"] == e.track).all() and (g.loc[u.index, "track"] == u.track).all()
g.loc[e.index, VAL] = e[VAL]
seen = through(g.loc[g.index.difference(u.index)].reset_index(), "%.6f").set_index("clip_id")
g.loc[seen.index, VAL] = seen[VAL]
g.loc[u.index, VAL] = u[VAL]
d = through(fix_seam(through(g.reset_index(), None)), "%.6f")
if ANCHORS:
    b = d.set_index("clip_id")
    a = pd.read_csv(ANCHORS).set_index("clip_id")
    ov = pd.read_csv(OVERLAP).set_index("clip_id").score
    a = a[ov.reindex(a.index).fillna(0) < 0.995]
    assert a.index.isin(b.index).all()
    b.loc[a.index, VAL] = a[VAL].to_numpy()
    d = through(fix_seam(through(b.reset_index(), "%.7f")), "%.6f")
    print(f"anchors: replaced {len(a)} seen rows")
smp = pd.read_csv(Path(DATA) / "sample_submission.csv")
assert (d.clip_id.to_numpy() == smp.clip_id.to_numpy()).all()
d.to_csv(OUT, index=False, float_format="%.6f")
print(f"wrote {OUT}: exact {len(e)}, unseen {len(u)}, seen {len(d) - len(e) - len(u)}; validator:",
      validate(pd.read_csv(OUT), smp) or "OK")
