"""Engine-sound features per clip, on the same time grid as src/flow_feats.py (t_k = 0.02 + 0.2 k s).

Engine pitch is proportional to RPM, and speed = RPM x gear ratio, so the spectrum plus its short-term changes carry
speed (the regressor learns the gear from context). Per clip: decode the AAC track with PyAV, mono, resample to
16 kHz; for each t_k a 0.4 s Hann window centred on t_k ->
  64 log-mel bands (50 Hz - 8 kHz), spectral centroid, peak frequency in 150-1500 Hz (fundamental region),
  harmonic-product-spectrum f0 estimate (150-1500 Hz), RMS level      -> 68 features (float16).
Output <out>/shard_k.npz: clip_ids, offsets, t, A (n x 68). Clips with no audio get no rows.
Usage: env/bin/python -u -I src/audio_feats.py <data_dir> <out_dir> <k> <n> <workers> <clip_list.txt>
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import av
import numpy as np

SR, WIN, NMEL = 16000, 0.4, 64


def mel_fb(n_fft, sr=SR, n=NMEL, fmin=50.0, fmax=8000.0):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n + 2))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n, len(freqs)))
    for i in range(n):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
    return fb, freqs


N_FFT = int(WIN * SR)
FB, FREQS = mel_fb(N_FFT)
HANN = np.hanning(N_FFT)
LOW = (FREQS >= 150) & (FREQS <= 1500)


def clip_audio(path):
    try:
        with av.open(str(path)) as c:
            if not c.streams.audio:
                return None
            s = c.streams.audio[0]
            rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
            chunks = []
            for fr in c.decode(s):
                for o in rs.resample(fr):
                    chunks.append(o.to_ndarray().ravel())
            for o in rs.resample(None):
                chunks.append(o.to_ndarray().ravel())
            # video duration bounds the grid
            vs = c.streams.video[0]
            dur = float(vs.frames / 50.0) if vs.frames else len(np.concatenate(chunks)) / SR
    except Exception as e:
        print("ERR", path.name, e, flush=True)
        return None
    x = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    if len(x) < N_FFT:
        return None
    ts = np.arange(0.02, dur, 0.2)
    feats = []
    for t in ts:
        a = int(round((t - WIN / 2) * SR))
        seg = np.zeros(N_FFT, np.float32)
        lo, hi = max(a, 0), min(a + N_FFT, len(x))
        if hi > lo:
            seg[lo - a:hi - a] = x[lo:hi]
        spec = np.abs(np.fft.rfft(seg * HANN))
        p = spec ** 2
        mel = np.log(FB @ p + 1e-8)
        cen = (FREQS * p).sum() / (p.sum() + 1e-12)
        pk = FREQS[LOW][np.argmax(p[LOW])]
        hps = spec.copy()
        for h in (2, 3, 4):
            dec = spec[::h]
            hps[:len(dec)] *= dec
            hps[len(dec):] = 0
        f0 = FREQS[LOW][np.argmax(hps[LOW])]
        rms = np.sqrt((seg ** 2).mean())
        feats.append(np.r_[mel, cen / 1000, pk / 1000, f0 / 1000, np.log(rms + 1e-6)])
    return ts.astype(np.float32), np.array(feats, np.float16)


def main():
    D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    k, n, workers = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    keep = Path(sys.argv[6]).read_text().split()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in sorted(set(keep))[k::n]:
        p = D / "train" / f"{c}.mp4"
        paths.append(p if p.exists() else D / "validation" / f"{c}.mp4")
    print(f"shard {k}/{n}: {len(paths)} clips", flush=True)
    t0 = time.time()
    ids, ts, As = [], [], []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(clip_audio, paths, chunksize=4)):
            if r is not None:
                ids.append(paths[i].stem); ts.append(r[0]); As.append(r[1])
            if i % 1000 == 0:
                print(f"  {i}/{len(paths)} {time.time() - t0:.0f}s", flush=True)
    lens = np.array([len(t) for t in ts])
    np.savez(OUT / f"shard_{k}.npz", clip_ids=np.array(ids), offsets=np.r_[0, np.cumsum(lens)],
             t=np.concatenate(ts), A=np.concatenate(As))
    print(f"done: {len(ids)}/{len(paths)} clips with audio, {lens.sum()} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
