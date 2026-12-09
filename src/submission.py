"""Submission writer + validator for the F1-SLAM Kaggle competition (rules from the Evaluation page).

validate(df, sample) raises ValueError listing every problem:
  - exactly the sample's 10,440 clip_ids, each once; 16 columns in the official order;
  - track in the 23 circuits that appear in the data (never 2025_saudi_arabian), NFC-normalised;
  - fraction_start / fraction_end numeric within [0, 1]; no empty fields;
  - path points numeric (NaN allowed by the rules but costs the path score -> reported as a warning).
write(df, sample, path) normalises, validates and writes. fix_seam(df) moves rows that cross the lap line.
CLI: python -I src/submission.py <submission.csv> <sample_submission.csv>
"""
from __future__ import annotations

import sys
import unicodedata

import numpy as np
import pandas as pd

TRACKS = [
    "2025_abu_dhabi", "2025_australian", "2025_austrian", "2025_azerbaijan", "2025_bahrain", "2025_belgian",
    "2025_british", "2025_canadian", "2025_chinese", "2025_dutch", "2025_emilia-romagna", "2025_hungarian",
    "2025_italian", "2025_japanese", "2025_las_vegas", "2025_mexico_city", "2025_miami", "2025_monaco",
    "2025_qatar", "2025_singapore", "2025_spanish", "2025_são_paulo", "2025_united_states",
]
TRACKS = [unicodedata.normalize("NFC", t) for t in TRACKS]


def track_csv(data_dir, track: str):
    """Path of tracks/<track>.csv whatever Unicode form the filesystem stored (HPC: NFD 'são_paulo')."""
    from pathlib import Path
    d = Path(data_dir) / "tracks"
    for p in d.glob("*.csv"):
        if unicodedata.normalize("NFC", p.stem) == unicodedata.normalize("NFC", track):
            return p
    raise FileNotFoundError(f"no map for {track} in {d}")


def track_length(data_dir, track: str) -> float:
    """Length (m) of the map polyline, first point to last (not closed)."""
    xy = pd.read_csv(track_csv(data_dir, track))[["x_m", "y_m"]].to_numpy()
    return float(np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))[-1])


PATH_COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
COLS = ["clip_id", "track", "fraction_start", "fraction_end"] + PATH_COLS


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["track"] = df["track"].astype(str).map(lambda s: unicodedata.normalize("NFC", s))
    for c in COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[["fraction_start", "fraction_end"]] = df[["fraction_start", "fraction_end"]].clip(0, 1)
    return df[COLS]


def validate(df: pd.DataFrame, sample: pd.DataFrame) -> list[str]:
    errs, warns = [], []
    if list(df.columns) != COLS:
        errs.append(f"columns must be exactly {COLS}")
    if len(df) != len(sample):
        errs.append(f"{len(df)} rows, expected {len(sample)}")
    if df.clip_id.duplicated().any():
        errs.append(f"{df.clip_id.duplicated().sum()} duplicated clip_id")
    missing = set(sample.clip_id) - set(df.clip_id)
    extra = set(df.clip_id) - set(sample.clip_id)
    if missing or extra:
        errs.append(f"{len(missing)} clip_ids missing, {len(extra)} unknown")
    bad = ~df.track.isin(TRACKS)
    if bad.any():
        errs.append(f"{bad.sum()} rows with invalid track, e.g. {df.track[bad].unique()[:3].tolist()}")
    for c in ("fraction_start", "fraction_end"):
        v = pd.to_numeric(df[c], errors="coerce")
        if v.isna().any() or ((v < 0) | (v > 1)).any():
            errs.append(f"{c}: non-numeric or outside [0, 1]")
    if (df.fraction_end < df.fraction_start).any():
        warns.append(f"{(df.fraction_end < df.fraction_start).sum()} rows with end < start (span will be wrong)")
    p = df[PATH_COLS].apply(pd.to_numeric, errors="coerce")
    if p.isna().any(axis=1).any():
        warns.append(f"{p.isna().any(axis=1).sum()} rows with NaN path points (path score 0 for those)")
    if df.isna().any(axis=1).any() or (df.astype(str) == "").any(axis=1).any():
        warns.append("empty fields present (rules: no empty fields)")
    if errs:
        raise ValueError("; ".join(errs))
    return warns


def fix_seam(d: pd.DataFrame, eps: float = 1e-5) -> pd.DataFrame:
    """Train clips never cross the lap line (0 of 15,240 have fraction_end < fraction_start) and the metric compares raw
    fractions, so a row that crosses it loses its start and span terms. Move each crossing row to the side holding most
    of it, keeping its span; path points unchanged."""
    d = d.copy()
    for i in d.index[d.fraction_end < d.fraction_start]:
        a, b = 1 - d.at[i, "fraction_start"], d.at[i, "fraction_end"]  # before / after the line
        if b >= a:
            d.at[i, "fraction_start"], d.at[i, "fraction_end"] = eps, min(a + b + eps, 1 - eps)
        else:
            d.at[i, "fraction_start"], d.at[i, "fraction_end"] = max(1 - eps - (a + b), eps), 1 - eps
    return d


def write(df: pd.DataFrame, sample: pd.DataFrame, path: str) -> list[str]:
    df = normalise(df)
    df = df.set_index("clip_id").loc[sample.clip_id].reset_index()
    warns = validate(df, sample)
    df.to_csv(path, index=False, float_format="%.6f", encoding="utf-8")
    return warns


if __name__ == "__main__":
    sub = pd.read_csv(sys.argv[1]); smp = pd.read_csv(sys.argv[2])
    print(validate(normalise(sub), smp) or "OK")
