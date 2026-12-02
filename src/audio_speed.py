"""Speed from engine sound: per-frame (50 Hz) speed regression from log-mel audio (src/audio_mel.py).

Model: dilated residual 1D CNN over [globally standardised mel ; per-clip centred mel] (256 ch) -> speed (m/s) per
frame. L1 loss on telemetry speed. Clip distance = sum(v_hat) * 0.02 s (the span term of the metric in metres).
Validation, two schemes (holdout fold -1 never used for training or model selection):
  folds : splits/folds.csv folds 0-4 (seen circuits, lap-grouped)
  loco  : leave-circuits-out, 7 groups of 3 circuits incl. the two simulation triples (unseen-circuit proxy)
Baselines printed alongside: constant global mean speed; per-circuit mean speed (folds only).
Final mode trains on all non-holdout train clips (3 seeds) and predicts holdout + test.
Outputs <out>/: oof_<scheme>.csv (clip_id, fold, dist_true, dist_pred, ...), speed_<scheme>.npz (per-frame OOF
speed, offsets), test_speed.npz (final: per-frame speed for holdout + test clips), summary lines in the log.
Usage: python -u -I src/audio_speed.py <data_dir> <audio_dir> <folds.csv> <out_dir> folds|loco|final
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DATA, AUD, FOLDS, OUT, MODE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5]
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CROP, BS, EPOCHS, LR = 256, 64, 25, 2e-3
LOCO = [("2025_hungarian", "2025_singapore", "2025_british"), ("2025_japanese", "2025_canadian", "2025_bahrain"),
        ("2025_abu_dhabi", "2025_monaco", "2025_italian"), ("2025_australian", "2025_las_vegas", "2025_mexico_city"),
        ("2025_austrian", "2025_azerbaijan", "2025_belgian"), ("2025_chinese", "2025_emilia-romagna", "2025_qatar"),
        ("2025_spanish", "2025_united_states")]
torch.backends.cudnn.benchmark = True

# ---------------- data
parts = [np.load(p) for p in sorted(AUD.glob("audio_*.npz"))]
ids, split, mels = [], [], []
t_load = time.time()
for z in parts:  # read each array once (NpzFile re-reads + decompresses the member on every z[key] access)
    off, cids, sp, mel = z["offsets"], z["clip_ids"], z["split"], z["mel"]
    for i, c in enumerate(cids):
        ids.append(c)
        split.append(sp[i])
        mels.append(mel[off[i]:off[i + 1]].astype(np.float32))
    del mel
ids, split = np.array(ids), np.array(split)
del parts
mu = np.concatenate(mels[::20]).mean(0)
sd = np.concatenate(mels[::20]).std(0) + 1e-3


def prep(m):
    g = (m - mu) / sd
    return np.concatenate([g, g - np.median(g, 0, keepdims=True)], 1).T.astype(np.float16)  # (256, T)


X = [prep(m) if len(m) else np.zeros((256, 0), np.float16) for m in mels]
del mels
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
folds = pd.read_csv(FOLDS).set_index("clip_id")
TARGET = os.environ.get("TARGET", "speed")  # speed: telemetry speed_mps; xy: smoothed xy displacement speed
XY_SM = int(os.environ.get("XY_SM", "25"))  # centred moving-average window (frames of 20 ms) for TARGET=xy
if TARGET == "xy":
    # The metric's path points are telemetry xy; speed_mps integrates to a different within-clip shape
    # (holdout, true ends: s_path 0.939 vs 0.986 for the xy displacement integral).
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "x_m", "y_m"])
    V = {}
    for c, g in tel.groupby("clip_id", sort=False):
        xy = g[["x_m", "y_m"]].to_numpy(np.float64)
        v = np.r_[np.linalg.norm(np.diff(xy, axis=0), axis=1) / 0.02, 0.0]
        v[-1] = v[-2] if len(v) > 1 else 0.0
        V[c] = pd.Series(v).rolling(XY_SM, center=True, min_periods=1).mean().to_numpy(np.float32)
else:
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "speed_mps"])
    V = {c: g.speed_mps.to_numpy(np.float32) for c, g in tel.groupby("clip_id", sort=False)}
tri = np.where(split == 0)[0]
for i in tri:  # align lengths (telemetry n_samples == mel frames by construction; guard off-by-one)
    n = min(X[i].shape[1], len(V.get(ids[i], [])))
    X[i] = X[i][:, :n]
    V[ids[i]] = V[ids[i]][:n]
tri = np.array([i for i in tri if X[i].shape[1] >= 50])
track = tr.track.reindex(ids).to_numpy()
fold = folds.fold.reindex(ids).fillna(-9).astype(int).to_numpy()
print(f"{len(ids)} clips ({len(tri)} train usable), device {DEV}, load {time.time() - t_load:.0f} s", flush=True)


# ---------------- model
class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c, c, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(c), nn.GELU(),
                                 nn.Conv1d(c, c, 1), nn.BatchNorm1d(c))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class Net(nn.Module):
    def __init__(self, c=192):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.1), nn.Conv1d(256, c, 1), nn.BatchNorm1d(c), nn.GELU())
        self.body = nn.Sequential(*[Block(c, d) for d in (1, 2, 4, 8, 16, 1, 2, 4)])
        self.out = nn.Conv1d(c, 1, 1)

    def forward(self, x):
        return nn.functional.softplus(self.out(self.body(self.inp(x)))[:, 0]) * 30


def batches(idx, rng):
    idx = rng.permutation(idx)
    for b in range(0, len(idx) - BS + 1, BS):
        xb = np.zeros((BS, 256, CROP), np.float32)
        yb = np.zeros((BS, CROP), np.float32)
        mb = np.zeros((BS, CROP), np.float32)
        for k, i in enumerate(idx[b:b + BS]):
            n = X[i].shape[1]
            s = rng.integers(0, max(1, n - CROP + 1))
            e = min(n, s + CROP)
            xb[k, :, :e - s] = X[i][:, s:e]
            yb[k, :e - s] = V[ids[i]][s:e]
            mb[k, :e - s] = 1
        yield (torch.from_numpy(xb).to(DEV), torch.from_numpy(yb).to(DEV), torch.from_numpy(mb).to(DEV))


def train(idx, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Net().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), LR, weight_decay=1e-2)
    steps = EPOCHS * (len(idx) // BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
    m.train()
    for ep in range(EPOCHS):
        tot = 0.0
        for xb, yb, mb in batches(idx, rng):
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda" and torch.cuda.is_bf16_supported()):
                p = m(xb)
            loss = ((p.float() - yb).abs() * mb).sum() / mb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
            tot += loss.item()
    print(f"    trained {len(idx)} clips, last-epoch L1 {tot / max(1, len(idx) // BS):.2f} m/s", flush=True)
    return m.eval()


@torch.no_grad()
def predict(models, idx):
    out = {}
    for i in idx:
        x = torch.from_numpy(X[i][None]).to(DEV).float()
        out[i] = np.mean([m(x)[0].float().cpu().numpy() for m in models], 0) if X[i].shape[1] else np.zeros(0)
    return out


def report(name, D):
    for col in ("audio", "const", "trackmean"):
        if f"dist_{col}" not in D:
            continue
        e = (D[f"dist_{col}"] - D.dist_true).abs()
        s_span = np.clip(1 - e / 60, 0, None)
        tw = pd.DataFrame(dict(t=D.track, s=s_span)).groupby("t").s.mean().mean()
        print(f"  [{name}] {col:9s} dist err median {e.median():5.1f} m, p90 {e.quantile(0.9):5.1f} m, "
              f"rel median {(e / D.dist_true).median() * 100:4.1f} %; s_span proxy track-weighted {tw:.3f}", flush=True)
    if "mae_frame" in D:
        print(f"  [{name}] per-frame speed MAE {D.mae_frame.mean():.2f} m/s", flush=True)


def evaluate(scheme):
    pool = tri[fold[tri] >= 0]
    groups = [(f"fold{f}", pool[fold[pool] == f]) for f in range(5)] if scheme == "folds" else \
        [("+".join(t.replace("2025_", "") for t in g), pool[np.isin(track[pool], g)])
         for g in ([LOCO[int(os.environ["LOCO_ONLY"])]] if os.environ.get("LOCO_ONLY") else
                   LOCO[:int(os.environ.get("LOCO_N", len(LOCO)))])]
    tag = scheme + os.environ.get("LOCO_ONLY", "")
    rows, sp = [], {}
    gmean = np.mean(np.concatenate([V[ids[i]] for i in pool]))
    for name, va in groups:
        t0 = time.time()
        trn = np.setdiff1d(pool, va)
        m = train(trn)
        P = predict([m], va)
        tmean = pd.Series({t: np.mean(np.concatenate([V[ids[i]] for i in trn if track[i] == t]))
                           for t in np.unique(track[trn])})
        for i in va:
            v = V[ids[i]]
            sp[ids[i]] = P[i]
            rows.append(dict(clip_id=ids[i], track=track[i], group=name, n=len(v), dist_true=v.sum() * 0.02,
                             dist_audio=P[i].sum() * 0.02, dist_const=gmean * len(v) * 0.02,
                             dist_trackmean=tmean.get(track[i], np.nan) * len(v) * 0.02,
                             mae_frame=np.abs(P[i] - v).mean()))
        if scheme == "loco":  # holdout laps of the held-out circuits (never trained on): speeds for the gate's holdout look
            ho = tri[(fold[tri] == -1) & np.isin(track[tri], np.unique(track[va]))]
            sp.update({ids[i]: p for i, p in predict([m], ho).items()})
            print(f"    + {len(ho)} holdout clips predicted (not scored)", flush=True)
        report(name, pd.DataFrame([r for r in rows if r["group"] == name]))
        print(f"    ({time.time() - t0:.0f} s)", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / f"oof_{tag}.csv", index=False)
    k = list(sp)
    np.savez(OUT / f"speed_{tag}.npz", clip_ids=np.array(k), offsets=np.r_[0, np.cumsum([len(sp[c]) for c in k])],
             speed=np.concatenate([sp[c] for c in k]).astype(np.float16))
    print(f"== {scheme} overall", flush=True)
    report(scheme, D.dropna(axis=1, how="all") if scheme == "loco" else D)
    if scheme == "loco":
        print(D.groupby("track").apply(lambda d: (d.dist_audio - d.dist_true).abs().median()).round(1).to_string(),
              flush=True)


if MODE in ("folds", "loco"):
    evaluate(MODE)
elif MODE == "final":
    trn = tri[fold[tri] >= 0]
    models = [train(trn, s) for s in range(int(os.environ.get("NSEED", "3")))]
    for s, m in enumerate(models):
        torch.save(m.state_dict(), OUT / f"audio_speed_s{s}.pt")
    ho = tri[fold[tri] == -1]
    P = predict(models, ho)
    D = pd.DataFrame([dict(clip_id=ids[i], track=track[i], dist_true=V[ids[i]].sum() * 0.02,
                           dist_audio=P[i].sum() * 0.02, mae_frame=np.abs(P[i] - V[ids[i]]).mean()) for i in ho])
    report("holdout", D)
    te = np.where(split == 1)[0]
    P.update(predict(models, te))
    k = [i for i in list(ho) + list(te)]
    np.savez(OUT / "test_speed.npz", clip_ids=ids[k], split=split[k],
             offsets=np.r_[0, np.cumsum([len(P[i]) for i in k])],
             speed=np.concatenate([P[i] for i in k]).astype(np.float16))
    print(f"wrote test_speed.npz for {len(k)} clips (holdout {len(ho)}, test {len(te)})", flush=True)
