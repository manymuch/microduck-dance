#!/usr/bin/env python3
"""Procedural zero-dataset groove clip generator (50 Hz, 28-DoF backlash format).

Generates a smooth, beat-locked hip-sway + knee-bounce + head-bob reference motion
grounded via MuJoCo kinematics so users and CI can smoke-test training, ONNX export,
and REAL-LAT validation without downloading any external mocap dataset.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from duckdance.robot import (
    IDX14,
    flat_root_orientations,
    ground_and_pack_28,
    joint_limits_14,
    load_mujoco_model,
    load_profile,
    smoothstep,
)


def synthesize_groove(
    profile,
    *,
    duration_s: float = 6.0,
    bpm: float = 120.0,
    fps: float = 50.0,
    amp: float = 1.0,
    fade_s: float = 0.5,
    assets_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Build a feet-flat procedural groove motion for either MicroDuck or XGO Duck."""
    model = load_mujoco_model(profile, backlash=True, with_payload=True, assets_dir=assets_dir)
    data = mujoco.MjData(model)
    n = int(round(duration_s * fps)) + 1
    t = np.arange(n, dtype=np.float64) / fps
    beat_hz = bpm / 60.0
    # 1 sway cycle = 2 beats; knee bounce = 1 beat
    sway = np.sin(math.pi * beat_hz * t)
    bounce = 0.5 * (1.0 - np.cos(2.0 * math.pi * beat_hz * t))
    head_nod = np.sin(2.0 * math.pi * beat_hz * t - 0.35)
    head_yaw = np.sin(math.pi * beat_hz * t)

    env = smoothstep(t / max(fade_s, 1e-6)) * (1.0 - smoothstep((t - (duration_s - fade_s)) / max(fade_s, 1e-6)))
    a = amp * env

    q = np.tile(profile.home, (n, 1))
    # Lateral hip sway (matching roll sign so trunk translates laterally while feet stay flat)
    roll = np.radians(8.0) * a * sway
    q[:, IDX14["left_hip_roll"]] += roll
    q[:, IDX14["right_hip_roll"]] += roll

    # Symmetric upright knee-bend bounce (left/right mirror signs; ankle cancels hip+knee pitch so trunk stays upright)
    hip_p = np.radians(8.0) * a * bounce
    knee = np.radians(16.0) * a * bounce
    ank = np.radians(8.0) * a * bounce
    q[:, IDX14["left_hip_pitch"]] -= hip_p
    q[:, IDX14["right_hip_pitch"]] += hip_p
    q[:, IDX14["left_knee"]] -= knee
    q[:, IDX14["right_knee"]] += knee
    q[:, IDX14["left_ankle"]] -= ank
    q[:, IDX14["right_ankle"]] += ank
    # Apply robot's default CoM forward trunk trim (e.g. +1.5 deg for heavy-head XGO Duck)
    trim_rad = math.radians(float(profile.defaults.get("trunk_pitch_deg", 0.0)))
    q[:, IDX14["left_ankle"]] -= trim_rad * env
    q[:, IDX14["right_ankle"]] += trim_rad * env

    # Expressive duck head bob + gentle side-to-side look
    hp_scale = float(profile.defaults.get("head_pitch_scale", 0.8))
    q[:, IDX14["neck_pitch"]] += np.radians(10.0) * hp_scale * a * head_nod
    q[:, IDX14["head_pitch"]] += np.radians(12.0) * hp_scale * a * head_nod
    q[:, IDX14["head_yaw"]] += np.radians(16.0) * a * head_yaw
    q[:, IDX14["head_roll"]] += np.radians(8.0) * a * sway

    lim = joint_limits_14(model)
    q = np.clip(q, lim[:, 0], lim[:, 1])

    yaw_ref = np.radians(4.0) * a * sway
    rot, _ = flat_root_orientations(model, data, profile, q, yaw_ref)
    rot = R.from_rotvec(env[:, None] * rot.as_rotvec())

    pos = np.zeros((n, 3), dtype=np.float64)
    pos[:, 1] = 0.012 * a * sway
    pos[:, 2] = profile.stand_z
    return ground_and_pack_28(model, data, profile, q, pos, rot, fps=fps)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a procedural 50 Hz groove clip (zero dataset required).")
    ap.add_argument("--robot", default="microduck", choices=("microduck", "xgoduck_870g"))
    ap.add_argument("--out", required=True, help="Output .npz path")
    ap.add_argument("--duration", type=float, default=6.0, help="Clip duration in seconds (default: 6.0)")
    ap.add_argument("--bpm", type=float, default=120.0, help="Groove tempo in BPM (default: 120.0)")
    ap.add_argument("--amp", type=float, default=1.0, help="Motion amplitude scale (default: 1.0)")
    ap.add_argument("--assets-dir", type=Path, default=None, help="Optional override path to robot STL meshes")
    args = ap.parse_args()

    profile = load_profile(args.robot)
    arrays, audit = synthesize_groove(
        profile, duration_s=args.duration, bpm=args.bpm, amp=args.amp, assets_dir=args.assets_dir
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    audit["out"] = str(out)
    out.with_suffix(".json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if not k.startswith("per_joint_")}, indent=2))


if __name__ == "__main__":
    main()
