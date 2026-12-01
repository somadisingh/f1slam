"""Log-mel audio features per clip, 50 Hz frames aligned with the telemetry grid (t = 0, 0.02, ...).

Audio: AAC 48 kHz stereo -> mono 16 kHz. STFT n_fft 1024 (64 ms, Hann), hop 320 (20 ms), centred at t = k*0.02 s
relative to the first VIDEO frame (audio start offset taken from stream start times). 128 mel bands 30 Hz - 8 kHz,
log10(power + 1e-10). The F1 engine's firing frequency (V6, 3 fires/rev, <= 15k rpm -> <= 750 Hz) and its harmonics
sit well inside the band.
Output <out>/audio_<k>.npz: clip_ids, split (0 train / 1 test), offsets (n+1), mel (n_frames_total, 128) fp16,
a_off (audio start - video start, s).
Usage: python -u -I src/audio_mel.py <data_dir> <out_dir> <shard k> <n shards> [workers]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import av
import numpy as np

SR, NFFT, HOP, NMEL, FMIN, FMAX = 16000, 1024, 320, 128, 30.0, 8000.0


def mel_fb():
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), NMEL + 2))
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    fb = np.zeros((NMEL, len(f)), np.float32)
    for i in range(NMEL):
        lo, c, hi = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
    return fb


FB = mel_fb()
WIN = np.hanning(NFFT).astype(np.float32)


def feats(path):
    try:
        c = av.open(str(path))
        vs = c.streams.video[0]
        a = c.streams.audio[0]
        v0 = float(vs.start_time * vs.time_base) if vs.start_time is not None else 0.0
        a0 = float(a.start_time * a.time_base) if a.start_time is not None else 0.0
        dur = float(vs.duration * vs.time_base) if vs.duration else float(c.duration) / 1e6
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        chunks = []
        for fr in c.decode(a):
            for o in rs.resample(fr):
                chunks.append(o.to_ndarray().reshape(-1))
        for o in rs.resample(None):
            chunks.append(o.to_ndarray().reshape(-1))
        c.close()
        x = np.concatenate(chunks).astype(np.float32)
        off = a0 - v0
        n = int(round(dur / 0.02)) + 1
        centres = (np.arange(n) * 0.02 - off) * SR
        idx = (centres[:, None] - NFFT // 2 + np.arange(NFFT)[None, :]).astype(np.int64)
        xp = np.pad(x, (NFFT, NFFT))
        fr = xp[np.clip(idx + NFFT, 0, len(xp) - 1)] * WIN
        P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        return np.log10(P @ FB.T + 1e-10).astype(np.float16), off
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {path.name}: {e}", flush=True)
        return np.zeros((0, NMEL), np.float16), np.nan


if __name__ == "__main__":
    data, out, k, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    out.mkdir(parents=True, exist_ok=True)
    clips = [(0, p) for p in sorted((data / "train").glob("*.mp4"))] + \
            [(1, p) for p in sorted((data / "validation").glob("*.mp4"))]
    mine = clips[k::n]
    print(f"shard {k}/{n}: {len(mine)} clips, {workers} workers", flush=True)
    with Pool(workers) as pool:
        res = pool.map(feats, [p for _, p in mine], chunksize=8)
    lens = np.array([len(m) for m, _ in res])
    np.savez(out / f"audio_{k}.npz", clip_ids=np.array([p.stem for _, p in mine]),
             split=np.array([s for s, _ in mine], np.int8), offsets=np.r_[0, np.cumsum(lens)],
             mel=np.concatenate([m for m, _ in res]), a_off=np.array([o for _, o in res], np.float32))
    print(f"done: {lens.sum()} frames, failures {(lens == 0).sum()}, a_off median "
          f"{np.nanmedian([o for _, o in res]):.4f}", flush=True)
