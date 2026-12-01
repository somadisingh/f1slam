"""Screen and apply fine frame alignment (src/frame_align.py outputs) on top of A1 start/end.

new fs = fs_A1 + w * (fs_K - fs_A1) (wrapped difference), same for fe; optional confidence gate: only where the top
lap's affinity aff1 >= AMIN. screen: start/span part of the metric (0.25 s_start + 0.15 s_span, track-weighted) for
OOF and holdout per (K, w, AMIN). write: modified OOF csv / holdout parquet / test csv for one config, to be scored
with analysis/path_audio.py (oof / holdout / build, FSFE=1) so the path points follow the new ends.
usage:
  python analysis/align_eval.py screen <data> <align_dir>
  python analysis/align_eval.py write <data> <align_dir> K w AMIN <oof_in> <oof_out> <ho_in> <ho_out> <test_in> <test_out>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from speed_from_map import resample  # noqa: E402

mode, DATA, AD = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
A = pd.concat([pd.read_csv(f) for f in sorted(AD.glob("align_*.csv"))]).drop_duplicates(["clip_id", "role"])
L = {t: resample(DATA, t)[1] for t in A.track.unique()}
wd = lambda d: (d + 0.5) % 1 - 0.5  # noqa: E731


def apply(df, K, w, amin):
    fs, fe = df.fs_a1.to_numpy(), df.fe_a1.to_numpy()
    if K == 0:
        return fs, fe
    a, b = df[f"fs_k{K}"].to_numpy(), df[f"fe_k{K}"].to_numpy()
    ok = np.isfinite(a) & np.isfinite(b) & (df.aff1.fillna(-1).to_numpy() >= amin)
    nfs = np.where(ok, (fs + w * wd(np.nan_to_num(a) - fs)) % 1, fs)
    nfe = np.where(ok, (fe + w * wd(np.nan_to_num(b) - fe)) % 1, fe)
    return nfs, nfe


if mode == "screen":
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    for role in ("oof", "ho"):
        d = A[A.role == role].set_index("clip_id")
        t = tr.loc[d.index]
        Lv = d.track.map(L).to_numpy()
        print(f"== {role}: {len(d)} clips, aligned {d.fs_k10.notna().mean():.3f}; aff1 median {d.aff1.median():.3f}", flush=True)
        res = []
        for K in (0, 1, 3, 5, 10, 20):
            for w in ((1.0,) if K == 0 else (0.3, 0.5, 0.7, 1.0)):
                for amin in ((-1,) if K == 0 else (-1, 0.6, 0.7, 0.8)):
                    fs, fe = apply(d, K, w, amin)
                    es = Lv * np.abs(fs - t.fraction_start.to_numpy())
                    ep = Lv * np.abs((fe - fs) - (t.fraction_end - t.fraction_start).to_numpy())
                    part = 0.25 * np.clip(1 - es / 100, 0, 1) + 0.15 * np.clip(1 - ep / 60, 0, 1)
                    tw = pd.Series(part, index=d.index).groupby(d.track).mean().mean()
                    res.append(dict(K=K, w=w, amin=amin, tw=tw, es_med=np.median(es), es_mean=es.mean(),
                                    ep_med=np.median(ep), ep_mean=ep.mean()))
        r = pd.DataFrame(res)
        base = r.tw.iloc[0]
        r["gain"] = r.tw - base
        print(r.sort_values("tw", ascending=False).head(12).round(4).to_string(index=False), flush=True)
        print(f"   A1: e_start med {r.es_med.iloc[0]:.2f} mean {r.es_mean.iloc[0]:.2f}; e_span med {r.ep_med.iloc[0]:.2f} "
              f"mean {r.ep_mean.iloc[0]:.2f}", flush=True)
elif mode == "write":
    K, w, amin = int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    oin, oout, hin, hout, tin, tout = sys.argv[7:13]
    o = pd.read_csv(oin).set_index("clip_id")
    d = A[A.role == "oof"].set_index("clip_id").reindex(o.index).dropna(subset=["fs_a1"])
    fs, fe = apply(d, K, w, amin)
    o.loc[d.index, "fraction_start"], o.loc[d.index, "fraction_end"] = fs, fe
    o.reset_index().to_csv(oout, index=False)
    h = pd.read_parquet(hin)
    d = A[A.role == "ho"].set_index("clip_id").reindex(h.index).dropna(subset=["fs_a1"])
    fs, fe = apply(d, K, w, amin)
    h.loc[d.index, "fraction_start"], h.loc[d.index, "fraction_end"] = fs, fe
    h.to_parquet(hout)
    s = pd.read_csv(tin).set_index("clip_id")
    d = A[A.role == "test"].set_index("clip_id").reindex(s.index).dropna(subset=["fs_a1"])
    fs, fe = apply(d, K, w, amin)
    moved = np.abs(wd(fs - s.loc[d.index, "fraction_start"].to_numpy())) * d.track.map(L).to_numpy()
    s.loc[d.index, "fraction_start"], s.loc[d.index, "fraction_end"] = fs, fe
    s.reset_index().to_csv(tout, index=False, float_format="%.6f")
    print(f"wrote K={K} w={w} amin={amin}: oof {len(o)}, holdout {len(h)}, test rows changed {len(d)} "
          f"(start move median {np.median(moved):.2f} m, p90 {np.percentile(moved, 90):.1f} m)", flush=True)
