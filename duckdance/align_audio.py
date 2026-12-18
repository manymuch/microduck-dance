#!/usr/bin/env python3
"""Beat-lock any user-supplied song audio (e.g. original Village People 'Y.M.C.A.') to an existing timeline.json.

Lets you deploy a pre-trained dance policy (such as examples/ymca/deploy/) with your own
recording/pressing of the song without retraining: adjusts tiny tempo differences with
pitch-preserving ffmpeg `atempo` and shifts phase so beat 0 (and optional Chorus-1 chant)
lands on the exact beat grid of the dance motion.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from duckdance.analyze_song import analyze_audio


def _atempo_chain(ratio: float) -> str:
    """Build a valid ffmpeg atempo filter chain (each stage within [0.5, 2.0])."""
    parts = []
    r = float(ratio)
    while r > 2.0:
        parts.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        parts.append("atempo=0.5")
        r /= 0.5
    parts.append(f"atempo={r:.6f}")
    return ",".join(parts)


def align_audio(
    audio_path: Path,
    timeline_path: Path,
    out_path: Path,
    *,
    source_bpm: float | None = None,
    source_beat0: float | None = None,
    first_chant_s: float | None = None,
    target_chant_index: int = 0,
    sample_rate: int = 22050,
    mono: bool = True,
) -> dict:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required for duck-align (install ffmpeg on PATH).")

    tl = json.loads(timeline_path.read_text())
    target_bpm = float(tl["tempo"]["bpm"])
    target_beat0 = float(tl["tempo"]["beat0_s"])
    target_dur = float(tl["song"]["duration_s"])

    if source_bpm is None or (source_beat0 is None and first_chant_s is None):
        src_tl = analyze_audio(audio_path, bpm_hint=target_bpm)
        det_bpm = float(src_tl["tempo"]["bpm"])
        det_beat0 = float(src_tl["tempo"]["beat0_s"])
    else:
        det_bpm = float(source_bpm)
        det_beat0 = float(source_beat0 or 0.0)

    src_bpm = float(source_bpm) if source_bpm is not None else det_bpm
    src_beat0 = float(source_beat0) if source_beat0 is not None else det_beat0

    ratio = target_bpm / src_bpm
    if not (0.80 <= ratio <= 1.25):
        raise SystemExit(
            f"Tempo ratio {ratio:.4f} (source {src_bpm:.2f} BPM -> target {target_bpm:.2f} BPM) "
            f"is outside [0.80, 1.25]. Pass --source-bpm if half/double-time, or retrain for this song."
        )

    # After `atempo=ratio`, a source timestamp t_src lands at t_scaled = t_src / ratio.
    # Shift > 0 => pad silence at start; shift < 0 => trim leading audio.
    if first_chant_s is not None:
        chants = tl.get("chants") or tl.get("accents") or []
        if not chants or target_chant_index >= len(chants):
            raise SystemExit(f"timeline {timeline_path} has no chants[{target_chant_index}] for --first-chant-s")
        target_anchor = float(chants[target_chant_index]["start_s"])
        source_anchor_scaled = float(first_chant_s) / ratio
        shift_s = target_anchor - source_anchor_scaled
        anchor_desc = f"chants[{target_chant_index}] ({target_anchor:.4f}s)"
    else:
        source_anchor_scaled = src_beat0 / ratio
        shift_s = target_beat0 - source_anchor_scaled
        anchor_desc = f"beat0 ({target_beat0:.4f}s)"

    filters = [_atempo_chain(ratio)]
    if shift_s < -1e-4:
        trim_s = -shift_s
        filters.append(f"atrim=start={trim_s:.6f},asetpts=PTS-STARTPTS")
    elif shift_s > 1e-4:
        delay_ms = int(round(shift_s * 1000.0))
        filters.append(f"adelay={delay_ms}:all=1")
    filters.append(f"apad=whole_dur={target_dur:.4f}")
    filters.append(f"atrim=0:{target_dur:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(audio_path), "-af", ",".join(filters)]
    if mono:
        cmd += ["-ac", "1"]
    cmd += ["-ar", str(sample_rate)]
    if out_path.suffix.lower() == ".wav":
        cmd += ["-c:a", "pcm_s16le"]
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)

    return dict(
        audio=str(audio_path),
        timeline=str(timeline_path),
        out=str(out_path),
        source_bpm=round(src_bpm, 4),
        target_bpm=round(target_bpm, 4),
        tempo_ratio=round(ratio, 6),
        anchor=anchor_desc,
        shift_s=round(shift_s, 4),
        duration_s=round(target_dur, 4),
        sample_rate=sample_rate,
        channels=1 if mono else 2,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Beat-lock any audio recording to an existing dance timeline.json (zero retraining)."
    )
    ap.add_argument("--audio", required=True, type=Path, help="Input audio file (e.g. your own ymca.mp3)")
    ap.add_argument("--timeline", required=True, type=Path, help="Target dance timeline.json (e.g. examples/ymca/timeline.json)")
    ap.add_argument("--out", required=True, type=Path, help="Output audio (.wav for robot upload, or .mp3)")
    ap.add_argument("--source-bpm", type=float, default=None, help="Override detected source BPM")
    ap.add_argument("--source-beat0", type=float, default=None, help="Override detected source beat0 timestamp (s)")
    ap.add_argument(
        "--first-chant-s",
        type=float,
        default=None,
        help="Timestamp (s) of the first 'Y' chant in your recording; aligns Chorus 1 exactly even if intro length differs",
    )
    ap.add_argument("--sample-rate", type=int, default=22050, help="Output sample rate (22050 for robot media service)")
    ap.add_argument("--stereo", action="store_true", help="Keep stereo output (default: mono)")
    args = ap.parse_args()

    res = align_audio(
        args.audio,
        args.timeline,
        args.out,
        source_bpm=args.source_bpm,
        source_beat0=args.source_beat0,
        first_chant_s=args.first_chant_s,
        sample_rate=args.sample_rate,
        mono=not args.stereo,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
