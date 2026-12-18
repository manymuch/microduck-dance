#!/usr/bin/env python3
"""Band-limited GCC-PHAT audio alignment for syncing real-robot phone videos to song/simulation time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile


def _to_mono_f64(x: np.ndarray) -> np.ndarray:
    arr = x.astype(np.float64)
    return arr.mean(axis=1) if arr.ndim == 2 else arr


def gcc_phat(seg: np.ndarray, ref: np.ndarray) -> np.ndarray:
    n = 1 << int(np.ceil(np.log2(len(seg) + len(ref))))
    X = np.fft.rfft(ref, n) * np.conj(np.fft.rfft(seg, n))
    X /= np.abs(X) + 1e-12
    return np.fft.irfft(X, n)[: len(ref) - len(seg) + 1]


def align_audio(video_wav: Path, song_wav: Path, *, window_s: float = 4.0, step_s: float = 2.0) -> dict:
    sr_v, v = wavfile.read(str(video_wav))
    sr_s, s = wavfile.read(str(song_wav))
    if sr_v != sr_s:
        raise ValueError(f"Sample rate mismatch ({sr_v} vs {sr_s}); resample both to e.g. 16000 Hz mono WAV first.")
    sr = sr_v
    v, s = _to_mono_f64(v), _to_mono_f64(s)

    c = gcc_phat(v, s)
    k = int(np.argmax(c))
    order = np.argsort(c)[::-1]
    sec = next((int(i) for i in order if abs(int(i) - k) > int(sr * 0.3)), 0)
    if 0 < k < len(c) - 1:
        y0, y1, y2 = c[k - 1], c[k], c[k + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
    else:
        d = 0.0
    offset_s = float((k + d) / sr)

    windows = []
    vid_dur = len(v) / sr
    t0 = 0.0
    while t0 + window_s <= vid_dur:
        seg = v[int(t0 * sr) : int((t0 + window_s) * sr)]
        lo = max(0, int((offset_s + t0 - 0.5) * sr))
        hi = min(len(s), lo + len(seg) + sr)
        if hi - lo <= len(seg) + 2:
            t0 += step_s
            continue
        cc = gcc_phat(seg, s[lo:hi])
        j = int(np.argmax(cc))
        dd = 0.0
        if 0 < j < len(cc) - 1:
            y0, y1, y2 = cc[j - 1], cc[j], cc[j + 1]
            dd = float(0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2))
        w_off = float((lo + j + dd) / sr - t0)
        windows.append(dict(t0=round(t0, 2), t1=round(t0 + window_s, 2), offset_s=round(w_off, 4), z=round(float(cc[j] / (cc.std() + 1e-12)), 1)))
        t0 += step_s

    offs = [w["offset_s"] for w in windows if w["z"] >= 8.0]
    spread_ms = round((max(offs) - min(offs)) * 1000.0, 2) if len(offs) >= 2 else None
    return dict(
        song_time_minus_video_time_s=round(offset_s, 4),
        peak=round(float(c[k]), 5),
        peak_to_second_ratio=round(float(c[k] / max(abs(c[sec]), 1e-12)), 2),
        z_score=round(float(c[k] / (c.std() + 1e-12)), 1),
        window_spread_ms=spread_ms,
        windows=windows,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Align phone-recorded dance video audio to song WAV via GCC-PHAT.")
    ap.add_argument("--video-wav", required=True, type=Path, help="Mono WAV extracted from phone video")
    ap.add_argument("--song-wav", required=True, type=Path, help="Mono WAV of reference song (same sample rate)")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    res = align_audio(args.video_wav, args.song_wav)
    txt = json.dumps(res, indent=2)
    if args.out:
        args.out.write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
