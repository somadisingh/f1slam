"""Probe: DISK+LightGlue end placement on holdout clips (GPU). Same protocol as geo_end_probe (5 non-holdout ref laps,
+-W m around v4r1 prior). Estimators: inlier-count parabolic peak; zero crossing of similarity log-scale vs ref position.
Usage: lg_end_probe.py N_CLIPS N_WORKERS"""
import sys, glob, pickle, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(f"{R}/repo/splits/folds.csv").set_index("clip_id")
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
pr = pd.read_csv(f"{R}/preds/end_stack/ho_rows_v4r1.csv").set_index("clip_id")
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "track_fraction", "speed_mps"])
FR = {c: g.track_fraction.to_numpy() for c, g in tel.groupby("clip_id")}
V = {c: g.speed_mps.to_numpy() for c, g in tel.groupby("clip_id")}
W, NLAP, MAXF, Y0, Y1 = 30.0, 5, 50, 0.07, 0.47
def crop(f): return cv2.cvtColor(cv2.resize(f, (960, 540)), cv2.COLOR_BGR2GRAY)[int(540 * Y0):int(540 * Y1)]
def frames(path, idx):
    c = cv2.VideoCapture(path); out = {}; idx = sorted(set(idx)); c.set(1, idx[0]); k = idx[0]
    while k <= idx[-1]:
        ok, f = c.read()
        if not ok: break
        if k in idx: out[k] = crop(f)
        k += 1
    return out
def load(args):
    c, end = args
    k = tr.at[c, "track"]; Lk = L[k]; n = len(FR[c])
    p_pri = pr.at[c, "fraction_end" if end else "fraction_start"] * Lk
    qi = n - 1 if end else 0
    qd = frames(f"{D}/train/{c}.mp4", [max(qi - 3, 0), qi])
    if not qd: return None
    q = qd[max(qd)] if end else qd[min(qd)]
    cands = [r for r in tr.index[tr.track == k] if fo.at[r, "fold"] >= 0]
    rng = np.random.default_rng(abs(hash(c)) % 2**32); rng.shuffle(cands); refs = []
    for r in cands:
        P = FR[r] * Lk; P = p_pri + ((P - p_pri + Lk / 2) % Lk - Lk / 2)
        j = np.where(np.abs(P - p_pri) <= W)[0]
        if len(j) < 20 or j[0] == 0 or j[-1] == len(P) - 1: continue
        j = j[np.linspace(0, len(j) - 1, min(MAXF, len(j))).round().astype(int)]
        fr = frames(f"{D}/train/{r}.mp4", list(j)); j = np.array([i for i in j if i in fr])
        refs.append((P[j], np.stack([fr[i] for i in j])))
        if len(refs) >= NLAP: break
    p_true = tr.at[c, "fraction_end" if end else "fraction_start"] * Lk
    return dict(clip=c, track=k, end=end, p_pri=p_pri, p_true=p_true, v=V[c][qi], q=q, refs=refs)

def enc(a): return cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
def load_enc(a):
    t = load(a)
    if not t or not t["refs"]: return None
    t["q"] = enc(t["q"]); t["refs"] = [(P, [enc(x) for x in imgs]) for P, imgs in t["refs"]]; return t
if __name__ == "__main__":
    N, NW = int(sys.argv[1]), int(sys.argv[2])
    ho = [c for c in pr.index if c in FR]
    sel = np.random.default_rng(0).choice(ho, N, replace=False)
    with Pool(NW) as p: T = [t for t in p.imap_unordered(load_enc, [(c, e) for c in sel for e in (False, True)]) if t]
    pickle.dump(T, open(sys.argv[3], "wb")); print(len(T), "tasks")
