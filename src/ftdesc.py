"""Fine-tuned frame descriptor for metre-level along-track localisation (Track A pilot, trackB_log section 31).

Frames: src/ftdesc_frames.py crops (<FR>/<split>/<clip_id>.pkl, scenery band 448x112, every 3rd frame + path frames).
Backbone: DINOv2 ViT-B/14 (timm vit_base_patch14_dinov2.lvd142m, pretrained, public weights), last FT_BLOCKS blocks
fine-tuned. Descriptor: CLS projection (256) + 2x8 grid of patch-token projections (32 each) -> 768-d, L2-normalised.

Metric learning on train frames whose lap is not excluded (EXCL: holdout fold -1, plus fold k for OOF runs):
batch = NTRK tracks x P places x K laps; places on one track spaced 10-25 m apart, K frames per place from different laps
(different group_id first), each within +-1.5 m of the place. Loss per anchor: -log(sum_pos e^{s/tau} / (sum_pos + sum_neg)),
pos = same track and |ds| <= 3 m, neg = other track or |ds| >= 8 m.

Localisation: query = the six path frames round(q * T * 50) of each clip. DB = frames of non-excluded train laps on the same
track within +-WIN m of the prior point (the rows' own path point). Per DB lap: best frame, sub-frame parabolic refine of s;
estimate = median of the top NTOP laps. Output (donor_path.py format): clip_id, track, fv0..5 (prior), fd0..5 (estimate),
fq0..5 (IQR of the top laps), n_don, plus err0..5 (m, along-track vs telemetry truth) when truth exists.

usage:
  ftdesc.py train <tag>                         (STEPS=0: no training, raw CLS+mean descriptor = zero-shot baseline)
  ftdesc.py embed <tag> <train|test>
  ftdesc.py loc <tag> <rows.csv> <ho|oof|test> <out.csv>
"""
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

R = Path(os.environ.get("F1ROOT", "/scratch/pa2753/f1"))
D = R / "data"
FR = Path(os.environ.get("FR", R / "work/ftdesc/frames"))
OUTD = R / "work/ftdesc"
sys.path.insert(0, str(R / "repo_b/src"))
from submission import track_csv  # noqa: E402
from speed_from_map import resample  # noqa: E402

QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
FPS = 50.0
BACKBONE = os.environ.get("BACKBONE", "vit_base_patch14_dinov2.lvd142m")
FT_BLOCKS = int(os.environ.get("FT_BLOCKS", 4))
STEPS = int(os.environ.get("STEPS", 3000))
NTRK, P, K = int(os.environ.get("NTRK", 2)), int(os.environ.get("P", 8)), int(os.environ.get("K", 4))
TAU = float(os.environ.get("TAU", 0.05))
LR = float(os.environ.get("LR", 2e-5))
POS_M, NEG_M, TOL_M = 3.0, 8.0, 1.5
EXCL = [int(x) for x in os.environ.get("EXCL", "-1").split(",")]
WIN = float(os.environ.get("WIN", 40))
NTOP = int(os.environ.get("NTOP", 8))
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
cv2.setNumThreads(1)


# ----------------------------------------------------------------------------------------------------------- data
def meta():
    tr = pd.read_csv(D / "train.csv").set_index("clip_id")
    fo = pd.read_csv(R / "repo_b/splits/folds.csv").set_index("clip_id")
    for c in ("fold", "lap_id", "group_id"):
        tr[c] = fo[c].reindex(tr.index)
    return tr


def track_len():
    return {t: resample(D, t)[1] for t in sorted(pd.read_csv(D / "train.csv").track.unique())}


def tel_frac(ids):
    """clip_id -> (t_s, unwrapped track_fraction)."""
    te = pd.read_csv(D / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
    te = te[te.clip_id.isin(set(ids))]
    out = {}
    for c, x in te.groupby("clip_id", sort=False):
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        out[c] = (x.t_s.to_numpy(), u)
    return out


def load_pkl(split, c):
    with open(FR / split / f"{c}.pkl", "rb") as f:
        return pickle.load(f)


def dec(b, aug=None):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    if aug is not None:
        h, w = im.shape[:2]
        sc = aug.uniform(0.88, 1.0)
        ch, cw = int(h * sc), int(w * sc)
        y, x = aug.integers(0, h - ch + 1), aug.integers(0, w - cw + 1)
        im = cv2.resize(np.ascontiguousarray(im[y:y + ch, x:x + cw]), (w, h), interpolation=cv2.INTER_LINEAR)
        im = np.clip(im.astype(np.float32) * aug.uniform(0.75, 1.25) + aug.uniform(-20, 20), 0, 255)
    return np.ascontiguousarray(im)


def to_tensor(ims):
    x = (np.stack(ims).astype(np.float32) - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, raw=False):
        super().__init__()
        import timm
        self.b = timm.create_model(BACKBONE, pretrained=True, dynamic_img_size=True, num_classes=0)
        self.raw = raw
        Dm = self.b.embed_dim
        self.np = self.b.num_prefix_tokens
        for p in self.b.parameters():
            p.requires_grad = False
        if not raw:
            for blk in self.b.blocks[len(self.b.blocks) - FT_BLOCKS:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.b.norm.parameters():
                p.requires_grad = True
        self.hc = nn.Linear(Dm, 256)
        self.hp = nn.Linear(Dm, 32)

    def forward(self, x):
        f = self.b.forward_features(x)
        cls, pt = f[:, 0], f[:, self.np:]
        if self.raw:
            return F.normalize(torch.cat([F.normalize(cls, dim=-1), F.normalize(pt.mean(1), dim=-1)], 1), dim=-1)
        gh, gw = x.shape[2] // 14, x.shape[3] // 14
        g = self.hp(pt).transpose(1, 2).reshape(x.shape[0], 32, gh, gw)
        g = F.adaptive_avg_pool2d(g, (2, 8)).flatten(1)
        return F.normalize(torch.cat([F.normalize(self.hc(cls), dim=-1), F.normalize(g, dim=-1)], 1), dim=-1)


# ---------------------------------------------------------------------------------------------------------- train
class Places(torch.utils.data.IterableDataset):
    def __init__(self, tr, L):
        self.tr, self.L = tr, L

    def setup(self):
        tr = self.tr[~self.tr.fold.isin(EXCL)]
        tel = tel_frac(tr.index)
        bufs, offs, rows, pos = [], {}, [], 0
        for ci, c in enumerate(tr.index):
            if c not in tel or not (FR / "train" / f"{c}.pkl").exists():
                continue
            d = load_pkl("train", c)
            ln = np.array([len(b) for b in d["jpg"]])
            offs[ci] = pos + np.r_[0, np.cumsum(ln)]
            pos += int(ln.sum())
            bufs.append(np.frombuffer(b"".join(d["jpg"]), np.uint8))
            t, u = tel[c]
            s = (np.mod(np.interp(d["idx"] / FPS, t, u), 1)) * self.L[tr.at[c, "track"]]
            rows.append(pd.DataFrame(dict(ci=ci, j=np.arange(len(s)), s=s, track=tr.at[c, "track"],
                                          lap=str(tr.at[c, "lap_id"]), grp=str(tr.at[c, "group_id"]))))
        self.buf = np.concatenate(bufs)  # one array: no per-object refcounts, stays shared across forked workers
        self.offs = offs
        self.nclip = len(offs)
        fr = pd.concat(rows).sort_values(["track", "s"])
        self.T = {t: g.reset_index(drop=True) for t, g in fr.groupby("track")}
        self.tw = np.array([len(g) for g in self.T.values()], float)
        self.tw /= self.tw.sum()
        self.tn = list(self.T)
        print(f"train frames {len(fr)} clips {self.nclip} tracks {len(self.T)}", flush=True)

    def place(self, rng, t, s0):
        g, Lt = self.T[t], self.L[t]
        S = g.s.to_numpy()
        lo, hi = np.searchsorted(S, s0 - TOL_M), np.searchsorted(S, s0 + TOL_M)
        idx = np.arange(lo, hi)
        if s0 - TOL_M < 0:
            idx = np.r_[idx, np.arange(np.searchsorted(S, s0 - TOL_M + Lt), len(S))]
        if s0 + TOL_M > Lt:
            idx = np.r_[idx, np.arange(0, np.searchsorted(S, s0 + TOL_M - Lt))]
        if len(idx) < 2:
            return None
        c = g.iloc[idx]
        c = c.assign(d=np.abs((c.s - s0 + Lt / 2) % Lt - Lt / 2)).sort_values("d").drop_duplicates("ci")
        c = c.sample(frac=1, random_state=int(rng.integers(1 << 31)))
        pick, laps, grps = [], set(), set()
        for prefer in (True, False):
            for _, r in c.iterrows():
                if len(pick) == K:
                    break
                if r.lap in laps or (prefer and r.grp in grps):
                    continue
                pick.append(r)
                laps.add(r.lap)
                grps.add(r.grp)
        return pick if len(pick) >= 2 else None

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(1000 + (wi.id if wi else 0) + int(time.time()))
        while True:
            ims, tid, ss = [], [], []
            for t in rng.choice(self.tn, NTRK, replace=False, p=self.tw):
                Lt = self.L[t]
                s = rng.uniform(0, Lt)
                for _ in range(P):
                    for _try in range(5):
                        pk = self.place(rng, t, s % Lt)
                        if pk:
                            break
                        s += rng.uniform(10, 25)
                    if pk:
                        for r in pk:
                            o = self.offs[r.ci]
                            ims.append(dec(self.buf[o[r.j]:o[r.j + 1]], rng))
                            tid.append(self.tn.index(t))
                            ss.append(r.s)
                    s += rng.uniform(10, 25)
            yield to_tensor(ims), torch.tensor(tid), torch.tensor(ss, dtype=torch.float32)


def loss_fn(e, tid, s, L):
    sim = e @ e.T / TAU
    same = tid[:, None] == tid[None]
    d = (s[:, None] - s[None]).abs()
    d = torch.minimum(d, L[:, None] - d)
    eye = torch.eye(len(e), dtype=torch.bool, device=e.device)
    pos = same & (d <= POS_M) & ~eye
    neg = ~same | (d >= NEG_M)
    m = sim.masked_fill(~(pos | neg), -1e4).masked_fill(eye, -1e4)
    lse_all = torch.logsumexp(m, 1)
    lse_pos = torch.logsumexp(sim.masked_fill(~pos, -1e4), 1)
    ok = pos.any(1)
    return (lse_all - lse_pos)[ok].mean(), (sim.masked_fill(~pos, -1e4).max(1).values > m.masked_fill(pos, -1e4).max(1).values)[ok].float().mean()


def train(tag):
    od = OUTD / tag
    od.mkdir(parents=True, exist_ok=True)
    net = Net(raw=STEPS == 0).cuda()
    if STEPS == 0:
        torch.save(net.state_dict(), od / "model.pt")
        print("zero-shot model saved", flush=True)
        return
    tr, L = meta(), track_len()
    ds = Places(tr, L)
    ds.setup()
    Lt = torch.tensor([L[t] for t in ds.tn], device="cuda")
    dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=int(os.environ.get("NW", 12)), persistent_workers=True,
                                     prefetch_factor=4)
    bb = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("b.")]
    hd = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("b.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": LR}, {"params": hd, "lr": LR * 50}], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR, LR * 50], total_steps=STEPS, pct_start=0.05)
    net.train()
    t0, la, ac = time.time(), [], []
    for step, (x, tid, s) in enumerate(dl):
        if step >= STEPS:
            break
        x, tid, s = x.cuda(non_blocking=True), tid.cuda(), s.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = net(x)
        loss, acc = loss_fn(e.float(), tid, s, Lt[tid])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        la.append(loss.item())
        ac.append(acc.item())
        if (step + 1) % 100 == 0:
            print(f"step {step+1} loss {np.mean(la):.4f} top1pos {np.mean(ac):.3f} {time.time()-t0:.0f}s", flush=True)
            la, ac = [], []
    torch.save(net.state_dict(), od / "model.pt")
    print("saved", od / "model.pt", flush=True)


# ---------------------------------------------------------------------------------------------------------- embed
class Frames(torch.utils.data.IterableDataset):
    def __init__(self, split, ids):
        self.split, self.ids = split, ids

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        ids = self.ids[wi.id::wi.num_workers] if wi else self.ids
        for c in ids:
            p = FR / self.split / f"{c}.pkl"
            if not p.exists():
                continue
            d = load_pkl(self.split, c)
            for a in range(0, len(d["idx"]), 256):
                yield c, torch.from_numpy(d["idx"][a:a + 256]), to_tensor([dec(b) for b in d["jpg"][a:a + 256]])


def embed(tag, split):
    od = OUTD / tag
    net = Net(raw=STEPS == 0).cuda()
    net.load_state_dict(torch.load(od / "model.pt", map_location="cuda"))
    net.eval()
    ids = sorted(p.stem for p in (FR / split).glob("*.pkl"))
    dl = torch.utils.data.DataLoader(Frames(split, ids), batch_size=None, num_workers=int(os.environ.get("NW", 12)), prefetch_factor=4)
    C, I, E = [], [], []
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for n, (c, idx, x) in enumerate(dl):
            E.append(net(x.cuda(non_blocking=True)).float().cpu().numpy().astype(np.float16))
            I.append(idx.numpy())
            C += [c] * len(idx)
            if n % 2000 == 0:
                print(f"embed {split} chunk {n} frames {sum(map(len, I))} {time.time()-t0:.0f}s", flush=True)
    np.savez(od / f"emb_{split}.npz", clip=np.array(C), idx=np.concatenate(I), emb=np.concatenate(E))
    print("wrote", od / f"emb_{split}.npz", len(C), flush=True)


# ------------------------------------------------------------------------------------------------------------ loc
def mapf(t):
    m = pd.read_csv(track_csv(D, t))
    f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 20001)
    return fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)]


def proj(fd, xyd, p, fs, fe):
    w = fe - fs
    base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 3000)
    c = np.mod(base, 1)
    cx = np.c_[np.interp(c, fd, xyd[:, 0]), np.interp(c, fd, xyd[:, 1])]
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])


def loc(tag, rows_csv, kind, out):
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    od = OUTD / tag
    tr, L = meta(), track_len()
    rows = pd.read_csv(rows_csv).set_index("clip_id")
    if "track" not in rows:
        rows["track"] = tr.track.reindex(rows.index)
    qsplit = "test" if kind == "test" else "train"
    eb = np.load(od / "emb_train.npz")
    bc, bi, be = eb["clip"], eb["idx"], torch.from_numpy(eb["emb"]).to(DEV)
    if qsplit == "train":
        qc, qi, qe = bc, bi, be
    else:
        eq = np.load(od / "emb_test.npz")
        qc, qi, qe = eq["clip"], eq["idx"], torch.from_numpy(eq["emb"]).to(DEV)
    # DB frames: non-excluded train laps, with along-track position s
    excl = EXCL
    dbm = tr[~tr.fold.isin(excl)]
    tel = tel_frac(set(dbm.index) | (set(rows.index) if kind != "test" else set()))
    bdf = pd.DataFrame(dict(cid=bc, idx=bi, row=np.arange(len(bc))))
    bdf = bdf[bdf["cid"].isin(dbm.index)]
    bdf["track"] = tr.track.reindex(bdf["cid"]).to_numpy()
    bdf["lap"] = tr.lap_id.reindex(bdf["cid"]).astype(str).to_numpy()
    s = np.empty(len(bdf))
    for c, g in bdf.groupby("cid", sort=False):
        t, u = tel[c]
        s[bdf.index.get_indexer(g.index)] = np.mod(np.interp(g.idx / FPS, t, u), 1)
    bdf["f"] = s
    qdf = pd.DataFrame(dict(cid=qc, idx=qi, row=np.arange(len(qc))))
    qpos = {c: g for c, g in qdf[qdf["cid"].isin(rows.index)].groupby("cid", sort=False)}
    dur = tr.duration_s
    res = []
    for t, rr in rows.groupby("track"):
        if t not in L:
            continue
        Lt = L[t]
        fd_, xyd = mapf(t)
        B = bdf[bdf.track == t].sort_values(["cid", "idx"])
        Bf, Brow, Bclip = B.f.to_numpy(), B.row.to_numpy(), B["cid"].to_numpy()
        Blap = B.lap.to_numpy()
        BE = be[torch.from_numpy(Brow).to(DEV)]
        for c, r in rr.iterrows():
            if c not in qpos:
                continue
            fs = r.fraction_start
            fe = fs + (r.fraction_end - fs) % 1
            xy6 = r[[f"{a}{k}" for k in range(1, 7) for a in "xy"]].to_numpy(float).reshape(6, 2)
            fv = proj(fd_, xyd, xy6, fs, fe)
            g = qpos[c]
            T = dur.get(c, np.nan) if kind != "test" else (g.idx.max() + 1) / FPS
            want = np.round(QS * T * FPS).astype(int)
            gi = g.set_index("idx").row
            o = dict(clip_id=c, track=t)
            nd = []
            for k in range(6):
                if want[k] not in gi.index:
                    o[f"fv{k}"], o[f"fd{k}"], o[f"fq{k}"] = fv[k], np.nan, np.nan
                    continue
                q = qe[int(gi[want[k]])].float()
                dd = (Bf - np.mod(fv[k], 1) + 0.5) % 1 - 0.5
                m = np.abs(dd * Lt) <= WIN
                if kind == "oof":
                    m &= ~np.isin(Bclip, [c])
                if m.sum() < 10:
                    o[f"fv{k}"], o[f"fd{k}"], o[f"fq{k}"] = fv[k], np.nan, np.nan
                    continue
                ii = np.nonzero(m)[0]
                sim = (BE[torch.from_numpy(ii).to(DEV)].float() @ q).cpu().numpy()
                sub = pd.DataFrame(dict(i=ii, sim=sim, lap=Blap[ii], clip=Bclip[ii]))
                best = sub.loc[sub.groupby("lap").sim.idxmax()].sort_values("sim", ascending=False).head(NTOP)
                est = []
                for _, b in best.iterrows():
                    i0 = int(b.i)
                    x0 = dd[i0]
                    # parabolic refine with same-clip neighbours
                    if 0 < i0 < len(Bf) - 1 and Bclip[i0 - 1] == Bclip[i0] == Bclip[i0 + 1] and m[i0 - 1] and m[i0 + 1]:
                        sa, sb_ = (BE[[i0 - 1, i0 + 1]].float() @ q).cpu().numpy()
                        den = sa - 2 * b.sim + sb_
                        off = 0.5 * (sa - sb_) / den if den < 0 else 0.0
                        off = float(np.clip(off, -1, 1))
                        nb = dd[i0 + 1] if off > 0 else dd[i0 - 1]
                        x0 = x0 + abs(off) * (nb - x0)
                    est.append(x0)
                est = np.array(est)
                o[f"fv{k}"] = fv[k]
                o[f"fd{k}"] = fv[k] + np.median(est)
                o[f"fq{k}"] = np.subtract(*np.percentile(est, [75, 25]))
                o[f"top1_{k}"] = fv[k] + est[0]
                nd.append(len(est))
            o["n_don"] = min(nd) if nd else 0
            if kind != "test" and c in tel:
                tt, u = tel[c]
                TT = tt[-1] + 0.02
                tf = np.interp(QS * TT, tt, u)
                for k in range(6):
                    for nm in ("fd", "top1_", "fv"):
                        v = o.get(f"{nm}{k}", np.nan)
                        o[f"e_{nm}{k}"] = abs(((v - tf[k] + 0.5) % 1) - 0.5) * Lt
            res.append(o)
        print(t, len(rr), flush=True)
    d = pd.DataFrame(res)
    d.to_csv(out, index=False, float_format="%.7f")
    if kind != "test":
        for nm, lab in (("fv", "prior (rows)"), ("fd", f"median top-{NTOP} laps"), ("top1_", "top-1 lap")):
            e = d[[f"e_{nm}{k}" for k in range(6)]].mean(1)
            print(f"{lab:22s} clip-median along-track |err| {np.nanmedian(e):.2f} m  point-median "
                  f"{np.nanmedian(d[[f'e_{nm}{k}' for k in range(6)]].to_numpy()):.2f} m  n={e.notna().sum()}", flush=True)
    print("wrote", out, len(d), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "train":
        train(sys.argv[2])
    elif mode == "embed":
        embed(sys.argv[2], sys.argv[3])
    elif mode == "loc":
        loc(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
