"""Weak-spot diagnostics of the seen-circuit pipeline (v5m recipe) on OOF folds, plus test-vs-train shift.

Inputs: per-clip OOF diagnostics from analysis/end_stack.py (env OOF_OUT; base_* = pre-stack path_audio rows,
unprefixed = final stacked rows), train.csv, splits/folds.csv, the three frame_align dirs (aff1, oof and test roles),
the final submission (test rows) and the exact-footage / anchor lists.
Metric per clip: ok * (0.10 + 0.25 s_start + 0.15 s_span + 0.50 s_path); scores are track-weighted means.
Usage: python -I analysis/scan_diag.py <data> <oof_diag.csv> <align_root> <sub.csv> <exact.csv> <anchor_rows.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from a1_hmm import load_maps  # noqa: E402

DATA, DIAG, AL, SUB, EXACT, ANCH = sys.argv[1:7]
DATA, AL = Path(DATA), Path(AL)
pd.set_option("display.width", 200)
d = pd.read_csv(DIAG).set_index("clip_id")
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
maps = load_maps(DATA)
d["T"] = tr.duration_s.reindex(d.index)
d["L"] = d.track.map(lambda t: maps[t][2])
# bands use the TRUE fractions (train.csv), so they do not select on prediction error
d["span_m"] = (tr.fraction_end - tr.fraction_start).reindex(d.index) * d.L
d["speed"] = d.span_m / d["T"]
d["pos"] = tr.fraction_start.reindex(d.index)
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
d["fold"] = fo.fold.reindex(d.index)
d["lap"] = d.track + ":" + fo.lap_id.reindex(d.index).astype(str)
al = pd.concat([pd.read_csv(f, usecols=["clip_id", "role", "aff1"]) for f in (AL / "align_seg2full").glob("align_*.csv")])
aff = al.set_index("clip_id").aff1
d["aff1"] = aff.reindex(d.index)


def tw(s, by="track"):
    return s.groupby(d[by]).mean().mean()


print(f"OOF clips {len(d)}, tracks {d.track.nunique()}")
print(f"track-weighted score: base (path_audio) {tw(d.base_score):.4f} -> final {tw(d.score):.4f}")
loss = pd.DataFrame({
    "track_miss": (1 - d.ok) * 1.0,
    "start": d.ok * 0.25 * (1 - d.s_start),
    "span": d.ok * 0.15 * (1 - d.s_span),
    "path": d.ok * 0.50 * (1 - d.s_path),
})
tot = 1 - tw(d.score)
print("\n== where the seen OOF loss is (track-weighted, sums to 1 - score) ==")
for c in loss:
    v = tw(loss[c])
    print(f"  {c:10s} {v:.4f}  ({v / tot:5.1%} of the loss)")
print(f"  medians: e_start {d.e_start.median():.2f} m, e_span {d.e_span.median():.2f} m, e_path {d.e_path.median():.4f} (RMSE/len)")
print(f"  s_path saturation: s_path = 1 - (rmse/len)/0.20, so e_path 0.02 costs 0.05 s_path = 0.025 score")

print("\n== per track (sorted by final score) ==")
pt = d.groupby("track").agg(n=("score", "size"), score=("score", "mean"), base=("base_score", "mean"),
                            s_start=("s_start", "mean"), s_span=("s_span", "mean"), s_path=("s_path", "mean"),
                            e_start_med=("e_start", "median"), e_span_med=("e_span", "median"),
                            e_path_med=("e_path", "median"), speed=("speed", "median"), T=("T", "median"),
                            L=("L", "first"))
pt["gain"] = pt.score - pt.base
pt["loss_share"] = (1 - pt.score) / (1 - pt.score).sum()
print(pt.sort_values("score").round(4).to_string())


def band(col, edges, label):
    b = pd.cut(d[col], edges)
    g = d.groupby(b, observed=True).agg(n=("score", "size"), score=("score", "mean"), s_start=("s_start", "mean"),
                                         s_span=("s_span", "mean"), s_path=("s_path", "mean"),
                                         e_start=("e_start", "median"), e_span=("e_span", "median"),
                                         e_path=("e_path", "median"))
    print(f"\n== by {label} ==")
    print(g.round(4).to_string())


band("speed", [0, 30, 45, 60, 70, 80, 200], "true mean speed (m/s)")
band("T", [0, 6, 8, 10, 12, 16], "clip duration (s)")
band("aff1", [0, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01], "frame-align aff1")
band("pos", [-0.01, 0.02, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.98, 1.01], "true start fraction (lap position)")

print("\n== tails ==")
for th in (0.6, 0.8, 0.9):
    m = d.score < th
    print(f"  score < {th}: {m.mean():.3%} of clips, {((1 - d.score)[m]).sum() / (1 - d.score).sum():.1%} of the loss")
print(f"  e_start > 25 m: {(d.e_start > 25).mean():.2%}; e_span > 20 m: {(d.e_span > 20).mean():.2%}; "
      f"e_path > 0.05: {(d.e_path > 0.05).mean():.2%}")
print("  worst 12 clips:")
print(d.sort_values("score")[["track", "score", "e_start", "e_span", "e_path", "speed", "T", "aff1", "fold"]].head(12)
      .round(3).to_string())

print("\n== stacker effect by aff1 band (final - base) ==")
b = pd.cut(d.aff1, [0, 0.8, 0.9, 1.01])
print((d.score - d.base_score).groupby(b, observed=True).agg(["size", "mean"]).round(4).to_string())

# ---------------- test vs train shift
sub = pd.read_csv(SUB).set_index("clip_id")
ex = set(pd.read_csv(EXACT).clip_id)
an = set(pd.read_csv(ANCH).clip_id)
seen = set(tr.track)
te = sub[sub.track.isin(seen)].copy()
te["kind"] = np.where(te.index.isin(ex), "exact", np.where(te.index.isin(an), "anchored", "test-only"))
te["aff1"] = aff.reindex(te.index)
te["L"] = te.track.map(lambda t: maps[t][2])
z = np.load(Path(DATA).parent / "work/a1_mlpe/a1_frames.npz")
nfr = pd.Series(z["n_frames"], index=z["clip_ids"])
te["T"] = nfr.reindex(te.index) / 50.0
te["speed"] = ((te.fraction_end - te.fraction_start) % 1) * te.L / te["T"]
print("\n== test seen rows by kind ==")
print(te.groupby("kind").agg(n=("track", "size"), aff1_med=("aff1", "median"), T_med=("T", "median"),
                             speed_med=("speed", "median")).round(3).to_string())
print(f"OOF: aff1 median {d.aff1.median():.3f}, T median {d['T'].median():.2f}, speed median {d.speed.median():.1f}")
print("\n== per track: test-only share and aff1 shift (test-only median - OOF median) ==")
to = te[te.kind == "test-only"]
x = pd.DataFrame({"n_test_seen": te.groupby("track").size(), "n_test_only": to.groupby("track").size(),
                  "aff1_test_only": to.groupby("track").aff1.median(), "aff1_oof": d.groupby("track").aff1.median(),
                  "oof_score": pt.score})
x["aff1_drop"] = x.aff1_oof - x.aff1_test_only
print(x.sort_values("aff1_drop", ascending=False).round(3).to_string())
print(f"\ncorr over tracks: OOF score vs test-only aff1 drop {x.oof_score.corr(x.aff1_drop):+.2f}")
print("\n== OOF score vs aff1 (does low aff1 predict low score?) ==")
print(f"  corr(clip score, aff1) {d.score.corr(d.aff1):+.3f}; test-only clips with aff1 < 0.7: "
      f"{(to.aff1 < 0.7).mean():.1%}, OOF: {(d.aff1 < 0.7).mean():.1%}")

# ---------------- aff1 reweighting: what would OOF score if its aff1 mix matched the non-exact, non-anchored test rows?
# Caveat: aff1 is the best NCC near the A1-predicted position (src/frame_align.py). OOF queries search a database holding
# other laps of their own recording session; test rows may not. Low OOF aff1 is mostly localisation failure; low test aff1
# may partly be appearance shift. The estimate assumes the OOF aff1 -> score curve transfers. Treat it as a scenario.
print("\n== aff1 reweighting (OOF -> test rows that are neither exact nor anchored) ==")
E = [0, .6, .7, .75, .8, .85, .9, .95, 1.01]
d["ab"] = pd.cut(d.aff1, E)
to_b = pd.cut(to.aff1, E)
tab = pd.DataFrame({"oof_n": d.groupby("ab", observed=False).size(), "oof_score": d.groupby("ab", observed=False).score.mean(),
                    "test_n": to_b.value_counts().reindex(d.ab.cat.categories)})
tab["test_share"] = tab.test_n / tab.test_n.sum()
print(tab.round(4).to_string())
print(f"  test rows with missing aff1: {to.aff1.isna().sum()}")


def rw(dd, tw_tracks=False):
    if not tw_tracks:
        g = dd.groupby("ab", observed=False).score.mean()
        return float((g * tab.test_share).sum())
    # track-weighted: coarse bands per track (sparse otherwise), weights = that track's test share
    C = [0, .8, .9, 1.01]
    out = []
    for t, x in dd.groupby("track"):
        g = x.groupby(pd.cut(x.aff1, C), observed=False).score.mean()
        tt = to[to.track == t]
        w = pd.cut(tt.aff1, C).value_counts(normalize=True).reindex(g.index).fillna(0)
        g = g.fillna(x.score.mean())
        out.append(float((g * w).sum()) if len(tt) else np.nan)
    return float(np.nanmean(out))


rng = np.random.default_rng(0)
laps = d.lap.unique()
grp = {k: v for k, v in d.groupby("lap")}
for name, mask in (("all OOF", np.ones(len(d), bool)), ("excl. gross failures (e_start > 100 m)", (d.e_start <= 100).to_numpy())):
    dd = d[mask]
    est = rw(dd)
    bs = []
    for _ in range(200):
        b = pd.concat([grp[x] for x in rng.choice(laps, len(laps))])
        b = b[(b.e_start <= 100)] if mask.sum() < len(d) else b
        bs.append(rw(b))
    print(f"  {name}: OOF per-clip mean {dd.score.mean():.4f}; reweighted {est:.4f} "
          f"(lap bootstrap 95% [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]); "
          f"track-weighted coarse-band version {rw(dd, True):.4f} (OOF track-weighted {tw(dd.score) if mask.all() else dd.groupby('track').score.mean().mean():.4f})")
print("  implied unseen U from LB 0.92012 = (20 S + 3 U)/23: U = (23*0.92012 - 20 S)/3, dU/dS = -6.67")
