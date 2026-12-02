"""Rebuild inputs for a new TEST-side A1 (src/a1_session.py) without redoing the OOF / holdout side.

prep:  <old_inputs> <old_a1_dir> <new_a1_dir> <old_align_root> <new_inputs> <new_align_root>
  - new_inputs/a1_oof.csv, a1_holdout.parquet: copied from old_inputs (unchanged, so the stacker trains on the same rows)
  - new_inputs/a1_test.csv: old a1_test.csv with every row that came from the old A1 (same track, fs, fe as the old
    A1 test.parquet) replaced by the new A1 row; overlap-copy and unseen rows stay as they were (analysis/rebuild_inputs.py)
  - new_align_root/queries/: test_changed.csv (test rows whose track / fs / fe changed: only these need frame_align
    again, since frame_align reads nothing else from A1), empty_oof.csv, empty_ho.parquet
merge: <old_align_root> <new_align_root>
  - for each align_seg{2,1,4}full file: old rows minus the changed test clips + their new rows from
    new_align_root/parts/seg{S}/ (same file membership as before), then the .locks/seg{S}_{task}/done markers that
    hpc/v5m_burst.sbatch waits for
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from submission import COLS, PATH_COLS  # noqa: E402

SEEN = ["2025_abu_dhabi", "2025_australian", "2025_austrian", "2025_azerbaijan", "2025_bahrain", "2025_belgian",
        "2025_british", "2025_canadian", "2025_chinese", "2025_emilia-romagna", "2025_hungarian", "2025_italian",
        "2025_japanese", "2025_las_vegas", "2025_mexico_city", "2025_monaco", "2025_qatar", "2025_singapore",
        "2025_spanish", "2025_united_states"]
mode = sys.argv[1]

if mode == "prep":
    OI, OA, NA, OAL, NI, NAL = map(Path, sys.argv[2:8])
    NI.mkdir(parents=True, exist_ok=True)
    (NAL / "queries").mkdir(parents=True, exist_ok=True)
    for f in ("a1_oof.csv", "a1_holdout.parquet"):
        shutil.copy2(OI / f, NI / f)
    sub = pd.read_csv(OI / "a1_test.csv").set_index("clip_id")
    old = pd.read_parquet(OA / "test.parquet")
    new = pd.read_parquet(NA / "test.parquet")
    old, new = (d.set_index("clip_id") if "clip_id" in d.columns else d for d in (old, new))
    v = ["fraction_start", "fraction_end"]
    o = old.reindex(sub.index)
    from_a1 = (o.track == sub.track) & ((o[v] - sub[v]).abs().max(axis=1) < 2e-6)
    print(f"a1_test rows from the old A1: {from_a1.sum()} of {len(sub)}")
    idx = sub.index[from_a1]
    n = new.reindex(idx)
    assert n.track.notna().all()
    track_change = (n.track != sub.loc[idx, "track"])
    print(f"track changed on {track_change.sum()} of them")
    out = sub.copy()
    out.loc[idx, COLS[1:]] = n[COLS[1:]].to_numpy()
    out.reset_index()[COLS].to_csv(NI / "a1_test.csv", index=False, float_format="%.6f")
    chk = pd.read_csv(NI / "a1_test.csv").set_index("clip_id")
    old_chk = sub
    d = (chk[v] - old_chk[v]).abs().max(axis=1)
    ch = chk[(d > 1e-9) | (chk.track != old_chk.track)]
    ch = ch[ch.track.isin(SEEN)]
    ch.reset_index()[COLS].to_csv(NAL / "queries/test_changed.csv", index=False)
    pd.DataFrame(columns=["clip_id", "fold"] + COLS[1:]).to_csv(NAL / "queries/empty_oof.csv", index=False)
    pd.DataFrame({c: pd.Series(dtype="float64") for c in COLS[2:]}).assign(track=pd.Series(dtype="object")) \
        .rename_axis("clip_id").to_parquet(NAL / "queries/empty_ho.parquet")
    dm = d[d > 1e-9] * 1.0
    print(f"seen test rows changed: {len(ch)}; |d fraction| median {dm.median():.5f} p90 {dm.quantile(.9):.5f}")
    print(ch.track.value_counts().to_string())

elif mode == "merge":
    OAL, NAL = map(Path, sys.argv[2:4])
    ch = set(pd.read_csv(NAL / "queries/test_changed.csv").clip_id)
    for sg in (2, 1, 4):
        # one-task-per-track runs (parts1, NCK=1) win over the 4-chunk runs (parts) of the same track
        one = {p.name for p in (NAL / f"parts1/seg{sg}").glob("align_*.csv")}
        one_t = {n[len("align_"):-len("_0.csv")] for n in one}
        parts = [p for p in sorted((NAL / f"parts/seg{sg}").glob("align_*.csv")) if p.name.rsplit("_", 1)[0][len("align_"):] not in one_t]
        parts = [p for p in parts + sorted((NAL / f"parts1/seg{sg}").glob("align_*.csv")) if p.stat().st_size > 1]
        parts = [d for d in (pd.read_csv(p) for p in parts) if len(d)]
        new = pd.concat(parts) if parts else pd.DataFrame(columns=["clip_id"])
        assert new.clip_id.is_unique and set(new.clip_id) == ch, (sg, len(set(new.clip_id)), len(ch))
        new = new.set_index("clip_id")
        od, nd = OAL / f"align_seg{sg}full", NAL / f"align_seg{sg}full"
        nd.mkdir(parents=True, exist_ok=True)
        tot = 0
        for f in sorted(od.glob("align_*.csv")):
            a = pd.read_csv(f)
            m = a.clip_id.isin(ch)
            rep = new.loc[a.clip_id[m]].reset_index()[a.columns]
            b = pd.concat([a[~m], rep]).sort_values("clip_id")
            assert len(b) == len(a)
            b.to_csv(nd / f.name, index=False)
            tot += len(b)
        print(f"seg{sg}: {len(list(nd.glob('align_*.csv')))} files, {tot} rows, {len(new)} test rows replaced")
    for sg in (2, 1, 4):
        for task in range(60):
            d = NAL / ".locks" / f"seg{sg}_{task}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "done").touch()
    print("done markers: 180")
