import sys; sys.path.insert(0, "repo/src")
import pandas as pd, numpy as np
from pathlib import Path
from submission import validate
src, unseen_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
g = pd.read_csv(src).set_index("clip_id")
f = pd.read_csv("preds/sub/sub_v4f_unseen_pseudo.csv").set_index("clip_id")
c = pd.read_csv("preds/sub/sub_v4c_drive_refine.csv").set_index("clip_id")
d = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id")
u = pd.read_csv(unseen_csv).set_index("clip_id")
ov = d.index[d.score >= 0.995]
cols = [x for x in f.columns if x != "track"]
assert (g.index == f.index).all() and (g.track == f.track).all()
g.loc[ov, cols] = c.loc[ov, cols]
un = ~g.track.isin(set(d.track))
assert set(u.index) == set(g.index[un]) and (u.track == g.loc[u.index].track).all()
g.loc[u.index, cols] = u[cols]
print("seen rows from", src, "| unseen rows from", unseen_csv, "| exact-footage rows kept", len(ov))
g.reset_index().to_csv(out, index=False, float_format="%.6f")
errs = validate(pd.read_csv(out), pd.read_csv("data/sample_submission.csv"))
print("validator:", errs if errs else "OK")
