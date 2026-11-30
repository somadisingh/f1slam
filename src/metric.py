"""Local re-implementation of the Kaggle F1-SLAM metric (from the competition Evaluation page).

clip = track * (0.10 + 0.25*s_start + 0.15*s_span + 0.50*s_path)
s_start = max(0, 1 - L*|fs_p - fs_t| / 100)
s_span  = max(0, 1 - L*|(fe_p-fs_p) - (fe_t-fs_t)| / 60)
s_path  = max(0, 1 - e_path/0.20), e_path = RMSE(sim-fitted pred, true) / max(true path length, 5)

Open points (not specified on the page, flagged):
 - "true path length": we default to the STRICTER reading, the polyline through the 6 true points
   (`path_len="six"`); `path_len="full"` uses the whole clip trajectory. The organiser baseline's 8.5 % path
   error matches a straight line under the 6-point reading (7.9 %), weak evidence for it (review v1).
 - NaN / inf in the six points -> path component 0 (as on the Kaggle page); start/end NaN -> treated as 0 score.
 - reflection in the similarity fit: default disallowed (proper rotation), `allow_reflection=True` to test.
 - "track-weighed mean": implemented as a plain mean over clips; `per_track=True` averages per true track.
"""
from __future__ import annotations

import numpy as np

W = dict(track=0.10, start=0.25, span=0.15, path=0.50)


def similarity_fit(P: np.ndarray, Q: np.ndarray, allow_reflection: bool = False) -> np.ndarray:
    """Least-squares similarity transform of P (n,2) onto Q (n,2) (Umeyama); returns fitted P."""
    mp, mq = P.mean(0), Q.mean(0)
    A, B = P - mp, Q - mq
    va = (A ** 2).sum()
    # degenerate prediction (all points equal, relative to its own magnitude): best fit is the centroid
    if va <= 1e-12 * max(1.0, float((P ** 2).sum())):
        return np.repeat(mq[None], len(P), 0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = 1.0 if allow_reflection else np.sign(np.linalg.det(U @ Vt)) or 1.0
    D = np.diag([1.0, d])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / va
    return s * A @ R + mq


def path_error(pred6: np.ndarray, true6: np.ndarray, true_len: float, allow_reflection=False) -> float:
    if not np.all(np.isfinite(pred6)):
        return np.inf
    fit = similarity_fit(pred6, true6, allow_reflection)
    rmse = np.sqrt(((fit - true6) ** 2).sum(1).mean())
    return rmse / max(true_len, 5.0)


def clip_scores(track_ok, e_start_m, e_span_m, e_path):
    s_start = np.nan_to_num(np.clip(1 - np.asarray(e_start_m, float) / 100.0, 0, 1), nan=0.0)
    s_span = np.nan_to_num(np.clip(1 - np.asarray(e_span_m, float) / 60.0, 0, 1), nan=0.0)
    s_path = np.clip(1 - np.asarray(e_path) / 0.20, 0, 1)
    s_path = np.where(np.isfinite(e_path), s_path, 0.0)
    comp = W["track"] + W["start"] * s_start + W["span"] * s_span + W["path"] * s_path
    return np.asarray(track_ok, float) * comp, dict(s_start=s_start, s_span=s_span, s_path=s_path)


def score(pred, truth, L: dict, true_paths: dict, path_len: str = "six", allow_reflection=False,
          per_track=False):
    """pred/truth: DataFrames indexed by clip_id with track, fraction_start, fraction_end (+ x1..y6 in pred).
    true_paths[clip_id] = (six (6,2) true points, full trajectory (n,2)) in metres."""
    import pandas as pd
    t = truth.loc[pred.index]
    ok = (pred.track.values == t.track.values)
    Lv = t.track.map(L).to_numpy()
    e_start = Lv * np.abs(pred.fraction_start.values - t.fraction_start.values)
    e_span = Lv * np.abs((pred.fraction_end - pred.fraction_start).values - (t.fraction_end - t.fraction_start).values)
    cols = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
    e_path = np.empty(len(pred))
    for i, cid in enumerate(pred.index):
        six, full = true_paths[cid]
        tl = (np.linalg.norm(np.diff(full, axis=0), axis=1).sum() if path_len == "full"
              else np.linalg.norm(np.diff(six, axis=0), axis=1).sum())
        e_path[i] = path_error(pred.loc[cid, cols].to_numpy(float).reshape(6, 2), six, tl, allow_reflection)
    s, parts = clip_scores(ok, e_start, e_span, e_path)
    out = pd.DataFrame(dict(track=t.track.values, ok=ok, e_start=e_start, e_span=e_span, e_path=e_path, score=s,
                            **parts), index=pred.index)
    final = out.groupby("track").score.mean().mean() if per_track else out.score.mean()
    return final, out
