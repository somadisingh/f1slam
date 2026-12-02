"""Adapt the audio speed model to test-lap audio (docs/trackB_log.md, "Test audio shift is per-lap").

On test laps that never appear in train, the final audio model (src/audio_speed.py) reads distances about 2 % long and
shrinks toward the mean speed (aud = 0.934 ref + 4.4 m/s, vs 0.985 ref + 0.6 on holdout). Two fixes:
  adabn  re-estimate BatchNorm statistics on test audio (no labels)
  ft     fine-tune from the final models with the train telemetry loss plus a clip-distance loss on seen-circuit test
         clips, label = current best seen span (v4h): |log(0.995 * sum v dt / span)|; BN statistics stay frozen.
Usage: python -u -I src/audio_adapt.py <data> <audio_dir> <folds.csv> <base_model_dir> <labels.csv> <out> val|final|adabn
labels.csv: clip_id, track, span (m), only (1 = clip's lap never seen in train: the evaluation set).
val:   leave-track-group-out over the 7 LOCO groups on `only` clips (seed 0). Prints |aud - span| for raw / adabn / ft.
final: 3 seeds on all labels; writes <out>/test_speed.npz (holdout + test, same keys as preds/audio_speed) for ft and
       <out>/adabn/test_speed.npz.
adabn: as final but BN re-estimation only (labels.csv used only to pick the test-only clips); writes <out>/adabn/.
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DATA, AUD, FOLDS, BASE, LAB, OUT, MODE = (Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]),
                                          sys.argv[5], Path(sys.argv[6]), sys.argv[7])
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = dict(device_type=DEV, dtype=torch.bfloat16, enabled=DEV == "cuda" and torch.cuda.is_bf16_supported())
CROP, BS, BT, KAPPA = 256, 64, 16, 0.995
EP, LR, LAM = 4, 2e-4, 30.0
LOCO = [("2025_hungarian", "2025_singapore", "2025_british"), ("2025_japanese", "2025_canadian", "2025_bahrain"),
        ("2025_abu_dhabi", "2025_monaco", "2025_italian"), ("2025_australian", "2025_las_vegas", "2025_mexico_city"),
        ("2025_austrian", "2025_azerbaijan", "2025_belgian"), ("2025_chinese", "2025_emilia-romagna", "2025_qatar"),
        ("2025_spanish", "2025_united_states")]
GROUP = {t: g for g, ts in enumerate(LOCO) for t in ts}

# ---------------- data (identical preprocessing to src/audio_speed.py)
parts = [np.load(p) for p in sorted(AUD.glob("audio_*.npz"))]
ids, split, mels = [], [], []
t0 = time.time()
for z in parts:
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
    return np.concatenate([g, g - np.median(g, 0, keepdims=True)], 1).T.astype(np.float16)


X = [prep(m) if len(m) else np.zeros((256, 0), np.float16) for m in mels]
del mels
pos = {c: i for i, c in enumerate(ids)}
folds = pd.read_csv(FOLDS).set_index("clip_id")
fold = folds.fold.reindex(ids).fillna(-9).astype(int).to_numpy()
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "speed_mps"])
V = {c: g.speed_mps.to_numpy(np.float32) for c, g in tel.groupby("clip_id", sort=False)}
tri = []
for i in np.where((split == 0) & (fold >= 0))[0]:
    n = min(X[i].shape[1], len(V.get(ids[i], [])))
    if n >= 50:
        X[i] = X[i][:, :n]
        V[ids[i]] = V[ids[i]][:n]
        tri.append(i)
tri = np.array(tri)
ho = np.where((split == 0) & (fold == -1))[0]
te = np.where(split == 1)[0]
lab = pd.read_csv(LAB)
lab = lab[lab.clip_id.isin(pos)].reset_index(drop=True)
lab["i"] = lab.clip_id.map(pos)
lab["g"] = lab.track.map(GROUP)
print(f"{len(ids)} clips, {len(tri)} train, {len(ho)} holdout, {len(te)} test, {len(lab)} labelled "
      f"({int(lab.only.sum())} test-only), device {DEV}, load {time.time() - t0:.0f} s", flush=True)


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


def load(s):
    m = Net().to(DEV)
    m.load_state_dict(torch.load(BASE / f"audio_speed_s{s}.pt", map_location=DEV))
    return m.eval()


def pad(idx):
    n = max(X[i].shape[1] for i in idx)
    xb = np.zeros((len(idx), 256, n), np.float32)
    mb = np.zeros((len(idx), n), np.float32)
    for k, i in enumerate(idx):
        xb[k, :, :X[i].shape[1]] = X[i]
        mb[k, :X[i].shape[1]] = 1
    return torch.from_numpy(xb).to(DEV), torch.from_numpy(mb).to(DEV)


def crops(rng):
    b = rng.choice(tri, BS, replace=False)
    xb = np.zeros((BS, 256, CROP), np.float32)
    yb = np.zeros((BS, CROP), np.float32)
    mb = np.zeros((BS, CROP), np.float32)
    for k, i in enumerate(b):
        n = X[i].shape[1]
        s = rng.integers(0, max(1, n - CROP + 1))
        e = min(n, s + CROP)
        xb[k, :, :e - s] = X[i][:, s:e]
        yb[k, :e - s] = V[ids[i]][s:e]
        mb[k, :e - s] = 1
    return torch.from_numpy(xb).to(DEV), torch.from_numpy(yb).to(DEV), torch.from_numpy(mb).to(DEV)


@torch.no_grad()
def adabn(m, idx, rng):
    """Re-estimate BN running statistics on the clips in idx (cumulative average)."""
    m = copy.deepcopy(m)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.reset_running_stats()
            mod.momentum = None
    m.train()
    idx = rng.permutation(idx)
    for b in range(0, len(idx), BT):
        xb, _ = pad(idx[b:b + BT])
        with torch.autocast(**AMP):
            m(xb)
    return m.eval()


def finetune(m, li, rng):
    """li: rows of lab used for the distance loss."""
    m = copy.deepcopy(m)
    opt = torch.optim.AdamW(m.parameters(), LR, weight_decay=1e-2)
    steps = EP * max(1, len(li) // BT)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.eval()
    I, S = lab.i.to_numpy()[li], lab.span.to_numpy()[li]
    tl, dl = 0.0, 0.0
    for st in range(steps):
        if st % max(1, len(li) // BT) == 0:
            perm = rng.permutation(len(li))
        k = perm[(st % max(1, len(li) // BT)) * BT:][:BT]
        xb, yb, mb = crops(rng)
        xt, mt = pad(I[k])
        with torch.autocast(**AMP):
            p, q = m(xb), m(xt)
        l1 = ((p.float() - yb).abs() * mb).sum() / mb.sum()
        d = KAPPA * 0.02 * (q.float() * mt).sum(1)
        ld = (torch.log(d.clamp_min(1.0)) - torch.log(torch.from_numpy(S[k]).to(DEV).float())).abs().mean()
        loss = l1 + LAM * ld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        tl, dl = tl + l1.item(), dl + ld.item()
    print(f"    ft {len(li)} labels, {steps} steps, mean L1 {tl / steps:.2f} m/s, mean |log d| {dl / steps:.4f}", flush=True)
    return m.eval()


@torch.no_grad()
def dist(models, idx):
    out = {}
    for b in range(0, len(idx), BT):
        bi = idx[b:b + BT]
        xb, mb = pad(bi)
        q = np.mean([(m(xb).float() * mb).cpu().numpy() for m in models], 0)
        for k, i in enumerate(bi):
            out[i] = q[k, :X[i].shape[1]]
    return out


def err(models, li):
    I = lab.i.to_numpy()[li]
    sp = dist(models, I)
    d = np.array([KAPPA * 0.02 * sp[i].sum() for i in I])
    return d - lab.span.to_numpy()[li]


def ho_err(models):
    sp = dist(models, ho)
    # vs true driven distance from telemetry (holdout clips; lengths may differ by a frame)
    e = [0.02 * (sp[i][:len(V[ids[i]])].sum() - V[ids[i]][:len(sp[i])].sum()) for i in ho if ids[i] in V]
    return np.abs(e)


def summ(name, e):
    return f"{name:6s} |err| med {np.median(np.abs(e)):5.1f}  bias {np.median(e):+5.1f}  p90 {np.quantile(np.abs(e), .9):5.1f}"


rng = np.random.default_rng(0)
if MODE == "val":
    base = load(0)
    rows = []
    for g in range(len(LOCO)):
        ev = np.where((lab.g == g) & (lab.only == 1))[0]
        trn = np.where(lab.g != g)[0]
        if len(ev) == 0:
            continue
        print(f"group {g} {LOCO[g]}: eval {len(ev)}, train labels {len(trn)}", flush=True)
        un = np.where(lab.g != g)[0]
        m_ab = adabn(base, np.concatenate([lab.i.to_numpy()[lab.only.to_numpy() == 1], te[::3]]), rng)
        m_ft = finetune(base, trn, rng)
        m_fa = finetune(m_ab, trn, rng)
        for name, m in [("raw", base), ("adabn", m_ab), ("ft", m_ft), ("ab+ft", m_fa)]:
            e = err([m], ev)
            rows += [dict(g=g, var=name, clip=lab.clip_id[j], track=lab.track[j], e=x) for j, x in zip(ev, e)]
            print("   ", summ(name, e), flush=True)
        if g in (0, 2):
            for name, m in [("raw", base), ("ft", m_ft)]:
                print(f"    holdout {name}: |dist err| med {np.median(ho_err([m])):.1f} m", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "val_rows.csv", index=False)
    print("ALL test-only seen clips, leave-group-out:")
    for name, g in r.groupby("var", sort=False):
        print("  ", summ(name, g.e.to_numpy()))
    print(r.assign(a=r.e.abs()).groupby(["track", "var"]).a.median().unstack().round(1).to_string())
else:
    allte = np.concatenate([ho, te])
    ms_ab, ms_ft = [], []
    for s in range(3):
        b = load(s)
        ab = adabn(b, np.concatenate([lab.i.to_numpy()[lab.only.to_numpy() == 1], te[::3]]), rng)
        ms_ab.append(ab)
        if MODE == "adabn":  # BN re-estimation only, no fine-tuning (no label values used)
            continue
        ms_ft.append(finetune(b if "ab" not in MODE else ab, np.arange(len(lab)), rng))
        torch.save(ms_ft[-1].state_dict(), OUT / f"audio_adapt_s{s}.pt")
    for tag, ms in ([("adabn", ms_ab)] if MODE == "adabn" else [("", ms_ft), ("adabn", ms_ab)]):
        d = OUT / tag
        d.mkdir(exist_ok=True)
        sp = dist(ms, allte)
        lens = [len(sp[i]) for i in allte]
        np.savez(d / "test_speed.npz", clip_ids=ids[allte], split=split[allte],
                 offsets=np.r_[0, np.cumsum(lens)].astype(np.int64),
                 speed=np.concatenate([sp[i] for i in allte]).astype(np.float16))
        print(f"wrote {d / 'test_speed.npz'}; holdout |dist err| med {np.median(ho_err(ms)):.1f} m", flush=True)
