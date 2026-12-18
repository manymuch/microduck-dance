#!/usr/bin/env python3
"""Analyze any song audio file into a sub-ms beat grid, bar energies, and coarse sections (timeline.json).

Uses HPSS percussive spectral flux + coarse-to-fine constant-tempo period/phase search
so beat alignment holds within a few milliseconds across full 3-5 minute tracks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d


def _spectral_flux(S: np.ndarray, freqs: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    m = (freqs >= band[0]) & (freqs < band[1])
    x = np.log1p(100.0 * S[m])
    d = np.maximum(0.0, np.diff(x, axis=1)).sum(0)
    return np.concatenate([[0.0], d])


def _grid_score(period: float, t0: float, dur: float, fr: float, envm: np.ndarray) -> float:
    n = int((dur - t0) / period)
    if n < 4:
        return 0.0
    idx = np.round((t0 + np.arange(n) * period) * fr).astype(int)
    idx = idx[(idx > 0) & (idx < len(envm))]
    return float(envm[idx].mean()) if len(idx) else 0.0


def analyze_audio(
    audio_path: Path,
    *,
    bpm_hint: float | None = None,
    bpm_min: float = 80.0,
    bpm_max: float = 175.0,
    title: str | None = None,
) -> dict:
    try:
        import librosa
    except ImportError as exc:
        raise SystemExit("librosa is required for analyze_song.py: pip install 'microduck-dance[audio]'") from exc

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    dur = len(y) / sr
    hop = 64
    yh, yp = librosa.effects.hpss(y, margin=2.0)
    S = np.abs(librosa.stft(yp, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    kick = _spectral_flux(S, freqs, (30.0, 150.0))
    full = _spectral_flux(S, freqs, (30.0, 11000.0))
    fr = sr / hop
    envm = maximum_filter1d(full, size=3)

    if bpm_hint is None:
        tempo, _ = librosa.beat.beat_track(y=yp, sr=sr)
        bpm_est = float(np.atleast_1d(tempo)[0])
        while bpm_est < bpm_min:
            bpm_est *= 2.0
        while bpm_est > bpm_max:
            bpm_est *= 0.5
    else:
        bpm_est = float(bpm_hint)

    p_est = 60.0 / bpm_est
    # Coarse search (+/- 2.5% around estimate)
    best = (-1.0, p_est, 0.0)
    for period in np.linspace(p_est * 0.975, p_est * 1.025, 161):
        for t0 in np.arange(0.0, period, 0.004):
            sc = _grid_score(period, t0, dur, fr, envm)
            if sc > best[0]:
                best = (sc, float(period), float(t0))
    _, period, t0 = best

    # Fine search (sub-ms period and phase)
    best2 = (-1.0, period, t0)
    for p in np.linspace(period - 0.0005, period + 0.0005, 41):
        for tt in np.arange(max(0.0, t0 - 0.012), t0 + 0.012, 0.0005):
            sc = _grid_score(p, tt, dur, fr, envm)
            if sc > best2[0]:
                best2 = (sc, float(p), float(tt))
    _, period, t0 = best2
    bpm = 60.0 / period

    nb = int((dur - t0) / period) + 1
    beats = t0 + np.arange(nb) * period
    beats = beats[beats < dur]

    # Downbeat phase (0..3) via harmonic chroma novelty + kick weight
    C = librosa.feature.chroma_cqt(y=yh, sr=sr, hop_length=512)
    tc = librosa.times_like(C, sr=sr, hop_length=512)

    def chroma_between(a: float, b: float) -> np.ndarray:
        m = (tc >= a) & (tc < b)
        v = C[:, m].mean(1) if m.any() else np.zeros(12)
        return v / (np.linalg.norm(v) + 1e-9)

    nov = np.zeros(len(beats))
    for i in range(1, len(beats) - 1):
        nov[i] = 1.0 - float(chroma_between(beats[i - 1], beats[i]) @ chroma_between(beats[i], beats[i + 1]))

    phase_scores = []
    for ph in range(4):
        b_idx = np.round(beats[ph::4] * fr).astype(int)
        b_idx = b_idx[(b_idx > 0) & (b_idx < len(kick))]
        k_score = float(maximum_filter1d(kick, size=3)[b_idx].mean()) if len(b_idx) else 0.0
        phase_scores.append(float(nov[ph::4].mean()) + 0.15 * k_score / (float(kick.mean()) + 1e-6))
    downbeat_mod4 = int(np.argmax(phase_scores))
    downbeats = beats[downbeat_mod4::4]

    # Per-bar RMS energy (0..1) so an agent can map verses/choruses/breaks cleanly
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    tr = librosa.times_like(rms, sr=sr, hop_length=512)
    bars = []
    raw_e = []
    for bi in range(len(downbeats)):
        b0 = downbeat_mod4 + 4 * bi
        b1 = min(len(beats) - 1, b0 + 4)
        t_start = float(beats[b0])
        t_end = float(beats[b1]) if b1 < len(beats) else float(dur)
        m = (tr >= t_start) & (tr < t_end)
        e = float(rms[m].mean()) if m.any() else 0.0
        raw_e.append(e)
        bars.append(dict(bar=bi + 1, start_beat=b0, end_beat=b0 + 4, start_s=round(t_start, 4), end_s=round(t_end, 4), rms=e))
    e_hi = float(np.percentile(raw_e, 95)) if raw_e else 1.0
    e_lo = float(np.percentile(raw_e, 5)) if raw_e else 0.0
    for b in bars:
        norm = float(np.clip((b["rms"] - e_lo) / max(e_hi - e_lo, 1e-9), 0.0, 1.0))
        b["energy"] = round(norm, 3)
        b["level"] = "high" if norm >= 0.68 else ("low" if norm <= 0.30 else "mid")
        del b["rms"]

    # Merge consecutive bars with identical energy level into coarse suggested sections
    sections = []
    for b in bars:
        if sections and sections[-1]["energy"] == b["level"]:
            sections[-1]["end_beat"] = b["end_beat"]
            sections[-1]["end_s"] = b["end_s"]
        else:
            sections.append(
                dict(
                    name=f"section_{len(sections) + 1:02d}",
                    start_beat=b["start_beat"],
                    end_beat=b["end_beat"],
                    start_s=b["start_s"],
                    end_s=b["end_s"],
                    energy=b["level"],
                )
            )

    return dict(
        song=dict(title=title or audio_path.stem, duration_s=round(dur, 4)),
        tempo=dict(
            bpm=round(bpm, 4),
            beat_period_s=round(period, 6),
            beat0_s=round(t0, 4),
            downbeat_beat_mod4=downbeat_mod4,
            n_beats=len(beats),
            beats_s=[round(float(x), 4) for x in beats],
            downbeats_s=[round(float(x), 4) for x in downbeats],
            method="HPSS percussive spectral flux + coarse-to-fine constant-tempo grid search",
        ),
        bars=bars,
        sections=sections,
        accents=[],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract BPM, sub-ms beat grid, and per-bar energy timeline.json from any audio file.")
    ap.add_argument("--audio", required=True, type=Path, help="Input audio file (.mp3, .wav, .flac, .m4a)")
    ap.add_argument("--out", required=True, type=Path, help="Output timeline.json path")
    ap.add_argument("--bpm-hint", type=float, default=None, help="Optional approximate BPM hint")
    ap.add_argument("--title", default=None, help="Optional song title metadata")
    args = ap.parse_args()

    tl = analyze_audio(args.audio, bpm_hint=args.bpm_hint, title=args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tl, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                out=str(args.out),
                duration_s=tl["song"]["duration_s"],
                bpm=tl["tempo"]["bpm"],
                beat0_s=tl["tempo"]["beat0_s"],
                downbeat_mod4=tl["tempo"]["downbeat_beat_mod4"],
                n_beats=tl["tempo"]["n_beats"],
                n_bars=len(tl["bars"]),
                n_sections=len(tl["sections"]),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
