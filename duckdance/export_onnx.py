#!/usr/bin/env python3
"""Export a slim [1, 668] -> [1, 14] runtime ONNX model and compute safety clamp_ranges.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from duckdance.robot import MOTOR_IDS, MOTOR_TO_NAME


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_slim_onnx(
    src: Path,
    out: Path,
    motion: Path,
    *,
    timeline: Path | None = None,
    robot: str = "microduck",
    song: str = "",
    alpha: float = 0.15,
    run_name: str = "",
) -> dict:
    import onnx
    import onnxruntime as ort
    from onnx.utils import Extractor

    m = onnx.load(str(src))
    meta = {p.key: p.value for p in m.metadata_props}
    sub = Extractor(m).extract_model(["obs"], ["actions"])
    names28 = meta["joint_names"].split(",")
    home28 = [float(v) for v in meta["default_joint_pos"].split(",")]
    act = [i for i, n in enumerate(names28) if not n.startswith("passive_")]
    mot = np.load(motion)

    new_meta = {
        "task_id": f"SuperMimic motion tracking ({robot})",
        "robot": robot,
        "run_path": run_name or meta.get("run_path", ""),
        "contract": "song_motion_window_v1",
        "joint_names": ",".join(names28[i] for i in act),
        "default_joint_pos": ",".join(f"{home28[i]:.6f}" for i in act),
        "action_scale": "1.0",
        "recommended_action_alpha": f"{alpha:.3f}",
        "obs_layout": (
            "[0:3] projected_gravity, [3:6] gyro rad/s, [6:20] q-home rad, [20:34] qd rad/s, "
            "[34:48] previous raw action, [48:608] 10 goal frames k+5i (i=0..9, clamped) x "
            "[joint_pos28, joint_vel28], [608:668] 10 x rot6d(R_robot^T R_ref) row-major first two cols"
        ),
        "goal_frames": "10",
        "goal_stride": "5",
        "motion_fps": f"{float(mot['fps']):.1f}",
        "motion_frames": str(len(mot["joint_pos"])),
        "motion_sha256": _sha256(motion),
    }
    if timeline is not None:
        new_meta["timeline_sha256"] = _sha256(timeline)
    if song:
        new_meta["song"] = song

    del sub.metadata_props[:]
    for k, v in new_meta.items():
        e = sub.metadata_props.add()
        e.key, e.value = k, v
    onnx.checker.check_model(sub)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(sub, str(out))

    s0 = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    s1 = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    err = 0.0
    for _ in range(16):
        x = rng.normal(size=(1, 668)).astype(np.float32)
        y0 = s0.run(["actions"], {"obs": x, "time_step": np.zeros((1, 1), np.float32)})[0]
        y1 = s1.run(["actions"], {"obs": x})[0]
        err = max(err, float(np.abs(y0 - y1).max()))
    assert err < 1e-5, f"ONNX extraction mismatch: max_abs_diff={err}"
    return dict(
        out=str(out),
        max_abs_diff=err,
        inputs=[(i.name, i.shape) for i in s1.get_inputs()],
        outputs=[(o.name, o.shape) for o in s1.get_outputs()],
        bytes=out.stat().st_size,
        motion_sha256=new_meta["motion_sha256"],
    )


def compute_clamp_ranges(
    motion: Path,
    out: Path,
    *,
    val_jsons: list[Path] | None = None,
    ref_margin_deg: float = 25.0,
    env_margin_deg: float = 5.0,
) -> dict:
    """Compute per-joint safety target clamp: (ref_range +- ref_margin) U (validated_passing_envelope +- env_margin)."""
    z = np.load(motion)
    names = [str(x) for x in z["joint_names"]]
    jp = np.degrees(z["joint_pos"])
    lo = {m: float(jp[:, names.index(MOTOR_TO_NAME[m])].min()) - ref_margin_deg for m in MOTOR_IDS}
    hi = {m: float(jp[:, names.index(MOTOR_TO_NAME[m])].max()) + ref_margin_deg for m in MOTOR_IDS}

    env_lo = {m: math.inf for m in MOTOR_IDS}
    env_hi = {m: -math.inf for m in MOTOR_IDS}
    n_pass = 0
    for jf in val_jsons or []:
        data = json.loads(jf.read_text())
        trials = data.get("trials", []) if isinstance(data, dict) else []
        for tr in trials:
            if not tr.get("passed") or not tr.get("tgt_range"):
                continue
            n_pass += 1
            for i, m in enumerate(MOTOR_IDS):
                env_lo[m] = min(env_lo[m], float(tr["tgt_range"][i][0]))
                env_hi[m] = max(env_hi[m], float(tr["tgt_range"][i][1]))

    clamp = {}
    for m in MOTOR_IDS:
        a, b = lo[m], hi[m]
        if n_pass:
            a = min(a, env_lo[m] - env_margin_deg)
            b = max(b, env_hi[m] + env_margin_deg)
        clamp[str(m)] = [round(a, 1), round(b, 1)]

    res = dict(
        clamp_deg=clamp,
        sources=dict(
            motion=motion.name,
            passing_runs=n_pass,
            ref_margin_deg=ref_margin_deg,
            env_margin_deg=env_margin_deg,
            envelope={str(m): [round(env_lo[m], 1), round(env_hi[m], 1)] for m in MOTOR_IDS} if n_pass else None,
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Export slim [1,668]->[1,14] ONNX and/or safety clamp_ranges.json.")
    ap.add_argument("--src", type=Path, help="SuperMimic checkpoints/<iter>/policy_motion.onnx")
    ap.add_argument("--out", type=Path, help="Output slim runtime ONNX path")
    ap.add_argument("--motion", required=True, type=Path, help="Reference 50 Hz backlash28 .npz")
    ap.add_argument("--timeline", type=Path, default=None, help="Optional timeline.json to hash into ONNX metadata")
    ap.add_argument("--robot", default="microduck", choices=("microduck", "xgoduck_870g"))
    ap.add_argument("--song", default="", help="Optional song title string")
    ap.add_argument("--alpha", type=float, default=0.15, help="Recommended EMA action alpha (default: 0.15)")
    ap.add_argument("--clamp-out", type=Path, default=None, help="Output safety clamp_ranges.json path")
    ap.add_argument("--val-json", type=Path, nargs="*", default=[], help="Validation JSON file(s) from duck-validate")
    args = ap.parse_args()

    report = {}
    if args.src and args.out:
        report["onnx"] = export_slim_onnx(
            args.src, args.out, args.motion, timeline=args.timeline, robot=args.robot, song=args.song, alpha=args.alpha
        )
    if args.clamp_out:
        report["clamp"] = compute_clamp_ranges(args.motion, args.clamp_out, val_jsons=args.val_json)
    if not report:
        ap.error("Provide --src & --out and/or --clamp-out")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
