"""Overlap branch: copy labels to clips that share exact footage with labelled train clips (X1 links).

Links: same-footage pairs from work/overlap/overlap_pairs.csv (mad <= 1, >= 25 aligned frames), convention
"frame t of clip_a <-> frame t + offset of clip_b". Frame i of a clip <-> telemetry sample i (t = i / 50 s).
For a target clip X, a BFS over links (through train or test clips, up to MAX_HOPS) gives every reachable train
clip T with a composed offset O (X frame t <-> T frame t + O). Each anchor fixes X's lap position on the frames it
covers: pos(t) = L * track_fraction_T[t + O]. Anchors are averaged per frame; frames not covered are extrapolated
by integrating the track's median speed profile, scaled to the speed observed over the EDGE frames at the
boundary. Then
  fraction_start = pos(0) / L, fraction_end = pos(n_frames) / L (T = n_frames / 50 s), six points = map xy at
  pos(q * n_frames), q = 0.25 ... 0.75.
Validation: every train clip that has a link is re-predicted with its own labels hidden (anchors = its linked
train clips only, which share its lap); scored with src/metric.py (6-point reading).
Usage: python -I src/overlap_labels.py <pairs_same.csv> <clips.csv> <data_dir> <out_dir>
  pairs_same.csv: clip_a, clip_b, offset, n_overlap, mad (pre-filtered to mad <= 1)
  clips.csv: clip_id, split (0 train / 1 test), n_frames
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import score  # noqa: E402
from submission import TRACKS, track_csv  # noqa: E402

MAD, MIN_OVL, MAX_HOPS, EDGE = 1.0, 25, 4, 25
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])


def main():
    PAIRS, CLIPS, DATA, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    OUT.mkdir(parents=True, exist_ok=True)
    pr = pd.read_csv(PAIRS)
    pr = pr[(pr.mad <= MAD) & (pr.n_overlap >= MIN_OVL)]
    clips = pd.read_csv(CLIPS).set_index("clip_id")
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    tel = pd.read_csv(DATA / "train_telemetry.csv",
                      usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps", "track_fraction"])
    ftel = {c: g.track_fraction.to_numpy() for c, g in tel.groupby("clip_id", sort=False)}
    maps = {}
    for t in TRACKS:
        m = pd.read_csv(track_csv(DATA, t))
        xy = m[["x_m", "y_m"]].to_numpy()
        maps[t] = (m.fraction.to_numpy(), xy, np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    # median speed profile per track over 5 m bins (holes interpolated) for extrapolation beyond anchors
    tel["track"] = tr.track.reindex(tel.clip_id).to_numpy()
    prof = {}
    for t, g in tel.groupby("track"):
        L = maps[t][2]
        nb = int(np.ceil(L / 5))
        b = np.minimum((g.track_fraction.to_numpy() * L / 5).astype(int), nb - 1)
        med = pd.Series(g.speed_mps.to_numpy()).groupby(b).median()
        prof[t] = np.interp(np.arange(nb), med.index.to_numpy(), med.to_numpy())
    adj = defaultdict(list)
    for a, b, o in zip(pr.clip_a, pr.clip_b, pr.offset):
        adj[a].append((b, int(o)))
        adj[b].append((a, -int(o)))
    print(f"links {len(pr)}; clips with a link {len(adj)} (test {int(clips.split.reindex(list(adj)).eq(1).sum())})",
          flush=True)

    def predict(x):
        """BFS from x; returns dict or None."""
        seen, q, anchors = {x: 0}, deque([(x, 0, 0)]), []
        while q:
            c, O, h = q.popleft()
            if c != x and clips.at[c, "split"] == 0:
                anchors.append((c, O))
            if h == MAX_HOPS:
                continue
            for d, o in adj[c]:
                if d not in seen:
                    seen[d] = O + o
                    q.append((d, O + o, h + 1))
        if not anchors:
            return None
        tracks = pd.Series([tr.at[c, "track"] for c, _ in anchors]).value_counts()
        track = tracks.index[0]
        L = maps[track][2]
        n = int(clips.at[x, "n_frames"])
        acc, cnt = np.zeros(n + 1), np.zeros(n + 1)
        for c, O in anchors:
            if tr.at[c, "track"] != track:
                continue
            f = ftel[c]
            t = np.arange(n + 1)
            ok = (t + O >= 0) & (t + O < len(f))
            acc[ok] += f[(t + O)[ok]] * L
            cnt[ok] += 1
        cov = cnt > 0
        t = np.arange(n + 1)
        pos = np.full(n + 1, np.nan)
        pos[cov] = acc[cov] / cnt[cov]
        ct = t[cov]
        if len(ct) == 0:  # anchors' telemetry does not reach any of x's frames
            return None
        # extrapolation beyond the covered range: integrate the track's median speed profile, scaled by the
        # ratio of the observed speed to the profile speed over the EDGE frames next to the boundary
        v = prof[track]
        vp = lambda p: v[min(max(int(p / 5), 0), len(v) - 1)]  # noqa: E731
        lo, hi = ct[:EDGE], ct[-EDGE:]
        def scale(idx):
            if len(idx) < 2:
                return 1.0
            obs = (pos[idx[-1]] - pos[idx[0]]) * 50 / (idx[-1] - idx[0])
            ref = np.mean([vp(pos[i]) for i in idx])
            return float(np.clip(obs / ref, 0.7, 1.3)) if ref > 0 else 1.0
        s_lo, s_hi = scale(lo), scale(hi)
        for i in range(ct[-1] + 1, n + 1):
            pos[i] = pos[i - 1] + vp(pos[i - 1]) * s_hi / 50
        for i in range(ct[0] - 1, -1, -1):
            pos[i] = pos[i + 1] - vp(pos[i + 1]) * s_lo / 50
        inner = ~cov & (t > ct[0]) & (t < ct[-1])
        pos[inner] = np.interp(t[inner], ct, pos[ct])
        pos = np.clip(pos, 0, L)
        fr, xy, _ = maps[track]
        f6 = np.interp(QS * n, t, pos) / L
        r = dict(clip_id=x, track=track, fraction_start=pos[0] / L, fraction_end=pos[n] / L,
                 coverage=cov[:n].mean(), n_anchors=len(anchors), track_votes=int(tracks.iloc[0]),
                 track_conflict=len(tracks) > 1)
        for j, f in enumerate(f6):
            r[f"x{j + 1}"], r[f"y{j + 1}"] = np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])
        return r

    # validation on linked train clips (own labels hidden: x is never its own anchor)
    tr_linked = [c for c in adj if c in clips.index and clips.at[c, "split"] == 0]
    rows = [r for r in (predict(c) for c in tr_linked) if r is not None]
    v = pd.DataFrame(rows).set_index("clip_id")
    tp = {}
    for cid, g in tel[tel.clip_id.isin(v.index)].groupby("clip_id"):
        full = g[["x_m", "y_m"]].to_numpy()
        T = tr.at[cid, "duration_s"]
        tp[cid] = (np.c_[np.interp(QS * T, g.t_s, full[:, 0]), np.interp(QS * T, g.t_s, full[:, 1])], full)
    s, per = score(v, tr, {t: maps[t][2] for t in TRACKS}, tp)
    per = per.join(v[["coverage", "n_anchors"]])
    per.to_csv(OUT / "eval_train_linked.csv")
    print(f"[train, labels hidden] clips {len(v)}: score {s:.4f}, track acc {per.ok.mean():.4f}, start err median "
          f"{per.e_start.median():.2f} m p90 {per.e_start.quantile(.9):.1f} m, span err median "
          f"{per.e_span.median():.2f} m, path err median {per.e_path.median():.4f}", flush=True)
    for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01)):
        m = (per.coverage >= lo) & (per.coverage < hi)
        if m.any():
            print(f"  coverage [{lo}, {hi}): n {m.sum()}, score {per.score[m].mean():.4f}, "
                  f"start med {per.e_start[m].median():.1f} m, span med {per.e_span[m].median():.1f} m")

    te = [c for c in adj if c in clips.index and clips.at[c, "split"] == 1]
    rows = [r for r in (predict(c) for c in te) if r is not None]
    if not rows:
        print("[test] no linked test clips")
        return
    t = pd.DataFrame(rows).set_index("clip_id")
    t.to_csv(OUT / "test_overlap_labels.csv")
    print(f"[test] linked clips {len(te)}, labelled via train anchors {len(t)} ({len(t) / 10440:.2%} of test); "
          f"coverage median {t.coverage.median():.3f}, >=0.95: {(t.coverage >= .95).sum()}; "
          f"track conflicts {int(t.track_conflict.sum())}", flush=True)
    print("  by track:", t.track.value_counts().to_dict())


if __name__ == "__main__":
    main()
