#!/usr/bin/env python3
"""Flat-foot SOMA BVH -> MicroDuck / XGO Duck 50 Hz 28-DoF backlash retargeter.

Supports two stages (can run together or separately):
  1. --bvh-dir + --soma-root (inside NVIDIA/soma-retargeter venv):
       Registers robot package + runs GPU Warp/Newton SOMA retargeting with FlatFootConditioner -> CSVs.
  2. --csv-dir (inside main microduck-dance/supermimic venv):
       Parses SOMA CSVs (cm, deg Euler xyz, deg joints), applies feasibility gating, speed cap, 4 Hz LPF,
       smoothstep HOME entry/exit, MuJoCo sole grounding, and 14->28 backlash packing -> 50 Hz .npz clips.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R, Slerp

from duckdance.robot import (
    J14,
    RobotProfile,
    ground_and_pack_28,
    joint_limits_14,
    load_mujoco_model,
    load_profile,
    smoothstep,
)

BODY_MAP = {
    "Hips": ("trunk_base", 300.0, 30.0),
    "Head": ("jaw_soft", 10.0, 2.0),
    "LeftLeg": ("upper_leg_left", 2.0, 0.05),
    "LeftShin": ("leg", 2.0, 0.05),
    "LeftFoot": ("ankle_left", 200.0, 50.0),
    "RightLeg": ("upper_leg_right", 2.0, 0.05),
    "RightShin": ("leg_2", 2.0, 0.05),
    "RightFoot": ("ankle_right", 200.0, 50.0),
}
IK_PARAMS = {
    "num_initialization_frames": 10,
    "num_stabilization_frames": 5,
    "ik_iterations": 24,
    "joint_limit_weight": 10.0,
    "smooth_joint_filter_weight": 10.0,
    "enable_post_processing": False,
    "enable_contact_processing": False,
}
FEET = (("LeftFoot", "LeftToeBase"), ("RightFoot", "RightToeBase"))


def _q_mul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def _q_inv(q):
    return np.asarray(q, dtype=np.float64) * np.array([-1.0, -1.0, -1.0, 1.0])


def _q_rot(q, v):
    q, v = np.asarray(q, dtype=np.float64), np.asarray(v, dtype=np.float64)
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _q_yaw(angle):
    angle = np.asarray(angle, dtype=np.float64)
    z = np.zeros_like(angle)
    return np.stack([z, z, np.sin(angle / 2.0), np.cos(angle / 2.0)], axis=-1)


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _heading_from_lateral(q, lateral_local):
    lat = _q_rot(q, lateral_local)
    return np.arctan2(lat[..., 1], lat[..., 0]) - np.pi / 2.0


class FlatFootConditioner:
    """Rewrites SOMA foot IK targets per frame so a duck with no ankle roll keeps both soles flat."""

    def __init__(self, pipe, skeleton, scaler_cfg, *, remove_toe_out=True, floor_clamp=True, remove_width_bias=True):
        import newton
        from soma_retargeter.utils import newton_utils

        self.remove_toe_out = remove_toe_out
        self.remove_width_bias = remove_width_bias
        self.floor_clamp = floor_clamp
        self.scale = float(scaler_cfg["human_scale_ratio"])
        self.mapped = list(pipe.mapped_joints)
        self.skip = pipe.num_initialization_frames + pipe.num_stabilization_frames

        model = pipe.ik_model
        state = model.state()
        model.joint_q.assign(np.asarray(scaler_cfg["reference_joint_q"], dtype=np.float32))
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        body_q = state.body_q.numpy().astype(np.float64)
        body_names = [newton_utils.get_name_from_label(l) for l in model.body_label]
        table = scaler_cfg["human_joint_offsets"]

        def ref_body(joint):
            link = body_names[pipe.mapped_body_link_pos_data[self.mapped.index(joint)][0]]
            tx = body_q[body_names.index(link)]
            return tx[:3], tx[3:7]

        hips_p, hips_q = ref_body("Hips")
        self.hips_idx = self.mapped.index("Hips")
        self.hips_lateral = _q_rot(_q_inv(hips_q), np.array([0.0, 1.0, 0.0]))
        self.hips_off_p = np.asarray(table["Hips"][0], dtype=np.float64)
        hips_human_p0 = hips_p - _q_rot(hips_q, self.hips_off_p)

        self.feet = []
        for foot_joint, toe_joint in FEET:
            ref_p, ref_q = ref_body(foot_joint)
            off_p = np.asarray(table[foot_joint][0], dtype=np.float64)
            off_q = np.asarray(table[foot_joint][1], dtype=np.float64)
            off_q /= np.linalg.norm(off_q)
            ti = skeleton.joint_index(toe_joint)
            bone = np.asarray(skeleton.reference_local_transforms[ti][:3], dtype=np.float64) * self.scale
            human_q0 = _q_mul(ref_q, _q_inv(off_q))
            human_p0 = ref_p - _q_rot(ref_q, off_p)
            ball0 = human_p0 + _q_rot(human_q0, bone)
            self.feet.append({
                "idx": self.mapped.index(foot_joint),
                "name": foot_joint,
                "off_p": off_p,
                "off_q": off_q,
                "bone": bone,
                "ref_q": ref_q,
                "ref_z": float(ref_p[2]),
                "stance_offset": ref_p - ball0,
                "ball_lateral0": float(ball0[1] - hips_human_p0[1]),
                "lateral": _q_rot(_q_inv(ref_q), np.array([0.0, 1.0, 0.0])),
            })

    def __call__(self, targets: np.ndarray) -> tuple[np.ndarray, dict]:
        out = np.array(targets, dtype=np.float32, copy=True)
        info = {}
        hips_q = targets[:, self.hips_idx, 3:7].astype(np.float64)
        hips_q /= np.linalg.norm(hips_q, axis=1, keepdims=True)
        pelvis_heading = _heading_from_lateral(hips_q, self.hips_lateral)
        pelvis_p = targets[:, self.hips_idx, 0:3].astype(np.float64) - _q_rot(hips_q, self.hips_off_p)
        pelvis_left = np.stack([-np.sin(pelvis_heading), np.cos(pelvis_heading), np.zeros_like(pelvis_heading)], axis=1)

        for foot in self.feet:
            p_eff = targets[:, foot["idx"], 0:3].astype(np.float64)
            q_eff = targets[:, foot["idx"], 3:7].astype(np.float64)
            q_eff /= np.linalg.norm(q_eff, axis=1, keepdims=True)
            human_q = _q_mul(q_eff, _q_inv(foot["off_q"]))
            human_p = p_eff - _q_rot(q_eff, foot["off_p"])
            ball = human_p + _q_rot(human_q, foot["bone"])

            heading = _heading_from_lateral(q_eff, foot["lateral"])
            toe_out = 0.0
            if self.remove_toe_out:
                rel = _wrap(heading - pelvis_heading)[self.skip:]
                low = ball[self.skip:, 2] <= np.percentile(ball[self.skip:, 2], 50)
                mean = np.arctan2(np.sin(rel[low]).mean(), np.cos(rel[low]).mean())
                toe_out = float(mean + np.median(_wrap(rel[low] - mean)))
            heading = heading - toe_out

            stance_offset = foot["stance_offset"].copy()
            width_bias = 0.0
            if self.remove_width_bias:
                lateral = np.sum((ball - pelvis_p) * pelvis_left, axis=1)[self.skip:]
                low = ball[self.skip:, 2] <= np.percentile(ball[self.skip:, 2], 50)
                width_bias = float(np.median(lateral[low]) - foot["ball_lateral0"])
                stance_offset[1] -= width_bias

            q_new = _q_mul(_q_yaw(heading), foot["ref_q"])
            p_new = ball + _q_rot(_q_yaw(heading), stance_offset)
            lifted = 0.0
            if self.floor_clamp:
                lifted = float(np.maximum(foot["ref_z"] - p_new[self.skip:, 2], 0.0).max())
                p_new[:, 2] = np.maximum(p_new[:, 2], foot["ref_z"])

            out[:, foot["idx"], 0:3] = p_new
            out[:, foot["idx"], 3:7] = q_new
            info[foot["name"]] = {
                "toe_out_deg": round(float(np.degrees(toe_out)), 2),
                "width_bias_mm": round(width_bias * 1000.0, 2),
                "floor_clamp_max_mm": round(lifted * 1000.0, 2),
            }
        return out, info


def build_soma_robot_package(soma_root: Path, profile: RobotProfile, assets_dir: Path | None = None) -> str:
    """Create SOMA Retargeter manifest + scaler + retargeter configs for MicroDuck or XGO Duck."""
    import newton
    import warp as wp
    import soma_retargeter.io.bvh as bvh_utils
    import soma_retargeter.pipelines.utils as pipeline_utils
    from soma_retargeter.animation.skeleton import SkeletonInstance
    from soma_retargeter.robotics import robot_registry
    from soma_retargeter.utils.space_conversion_utils import FacingDirectionType, SpaceConverter

    wp.config.log_level = getattr(wp, "LOG_WARNING", 30)
    robot_name = profile.name
    robots_root = soma_root / "assets" / "robotics"
    pkg = robots_root / profile.soma_pkg_sub
    desc = pkg / "desc"
    (desc / "meshes").mkdir(parents=True, exist_ok=True)
    (pkg / "configs").mkdir(parents=True, exist_ok=True)

    mesh_src = assets_dir or (profile.root_dir / "assets")
    if not mesh_src.exists():
        raise FileNotFoundError(f"Missing STL meshes at {mesh_src}. Run scripts/bootstrap.sh first.")
    for stl in sorted(mesh_src.glob("*.stl")):
        shutil.copy2(stl, desc / "meshes" / stl.name)

    xml_rel = f"desc/{robot_name}_walk.xml"
    (pkg / xml_rel).write_text(profile.xml_path.read_text().replace('meshdir="assets"', 'meshdir="meshes"'))

    scaler_rel = f"configs/soma_to_{robot_name}_scaler_config.json"
    retarget_rel = f"configs/soma_to_{robot_name}_retargeter_config.json"
    postproc_rel = f"configs/{robot_name}_post_processing_config.json"
    (pkg / "manifest.json").write_text(
        json.dumps({"name": robot_name, "desc": {"xml_path": xml_rel}, "retarget_configs": {"soma": retarget_rel}}, indent=4) + "\n"
    )

    robot_registry.register_robots_path(str(robots_root))
    robot_registry.registry.reload()
    builder = pipeline_utils.create_robot_builder(robot_name)
    model = builder.finalize()
    state = model.state()
    leaf = lambda s: s.split("/")[-1]
    body_names = [leaf(l) for l in model.body_label]
    joint_names = [leaf(l) for l in model.joint_label]
    q_start = model.joint_q_start.numpy()

    joint_q = model.joint_q.numpy().copy()
    for jn, val in zip(J14, profile.home):
        joint_q[int(q_start[joint_names.index(jn)])] = float(val)
    joint_q[0:3] = (0.0, 0.0, profile.stand_z)
    joint_q[3:7] = (0.0, 0.0, 0.0, 1.0)

    def fk(q):
        model.joint_q.assign(np.asarray(q, dtype=np.float32))
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        return state.body_q.numpy().copy()

    body_q = fk(joint_q)
    shape_names = [leaf(l) for l in model.shape_label]
    shape_body = model.shape_body.numpy()
    shape_tf = model.shape_transform.numpy()
    shape_scale = model.shape_scale.numpy()
    lows = []
    for sname in ("left_foot_collision", "right_foot_collision"):
        i = shape_names.index(sname)
        verts = np.asarray(model.shape_source[i].vertices, dtype=np.float64) * shape_scale[i]
        lows.append(min(float(wp.transform_point(wp.transform(*body_q[shape_body[i]]), wp.transform_point(wp.transform(*shape_tf[i]), wp.vec3(*v)))[2]) for v in verts))
    joint_q[2] -= min(lows)
    body_q = fk(joint_q)
    body_tx = lambda name: wp.transform(*body_q[body_names.index(name)])

    converter = SpaceConverter(FacingDirectionType.MUJOCO)
    zero_path = pipeline_utils.get_source_zero_pose_asset_path(pipeline_utils.SourceType.SOMA)
    skeleton, zero_anim = bvh_utils.load_bvh(zero_path)
    z_rot = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.radians(90.0)))
    soma = SkeletonInstance(skeleton, [0, 0, 0], wp.mul(z_rot, converter.transform(wp.transform_identity())))
    soma.set_local_transforms(zero_anim.get_local_transforms(0))
    soma_unscaled = soma.compute_global_transforms(scale=1.0)
    duck_hip_h = float(np.mean([body_tx(b).p[2] for b in ("upper_leg_left", "upper_leg_right")]))
    soma_hip_h = float(np.mean([float(soma_unscaled[skeleton.joint_index(j)][2]) for j in ("LeftLeg", "RightLeg")]))
    scale = duck_hip_h / soma_hip_h
    soma_scaled = soma.compute_global_transforms(scale=scale)

    offsets = {}
    for joint, (link, _, _) in BODY_MAP.items():
        src_tx = wp.transform(*soma_scaled[skeleton.joint_index(joint)])
        tgt_tx = body_tx(link)
        oq = wp.normalize(wp.mul(wp.quat_inverse(src_tx.q), tgt_tx.q))
        op = wp.quat_rotate(wp.quat_inverse(tgt_tx.q), tgt_tx.p - src_tx.p)
        offsets[joint] = [[round(float(op[i]), 6) for i in range(3)], [round(float(oq[i]), 6) for i in range(4)]]

    (pkg / scaler_rel).write_text(json.dumps({
        "human_type": "soma", "human_root": "Hips", "robot_type": robot_name, "robot_root": "trunk_base",
        "human_scale_ratio": scale, "reference_joint_q": [round(float(v), 10) for v in joint_q], "human_joint_offsets": offsets,
    }, indent=4) + "\n")
    (pkg / retarget_rel).write_text(json.dumps({
        **IK_PARAMS, "human_robot_scaler_config": scaler_rel, "post_processing": {"robot_config": postproc_rel},
        "smooth_joint_filter_objective_body_masks": {b: [round(float(v), 5) for v in vals] for b, vals in profile.smooth_masks.items()},
        "ik_match_table": {j: {"t_body": l, "r_body": l, "t_weight": float(tw), "r_weight": float(rw)} for j, (l, tw, rw) in BODY_MAP.items()},
    }, indent=4) + "\n")
    (pkg / postproc_rel).write_text(json.dumps({
        "contact_correction": {"transition_frames": 4, "propagation_ratio": 0.4, "rotation_propagation_ratio": 0.15, "enable_flatten_foot_plant": True, "sole_normal_local": [0.0, 0.0, 1.0]},
        "limb_stabilizer": {"ik_iterations": 20, "joint_limit_weight": 10.0, "effectors": {}, "ik_root": 0, "root_correction_ratio": 1.0, "root_smooth_alpha": 0.8, "ik_limbs": {}},
    }, indent=4) + "\n")
    print(f"[soma] registered '{robot_name}' (ref_z={joint_q[2]:.5f}m, scale={scale:.5f})")
    return robot_name


def run_bvh_retarget(soma_root: Path, profile: RobotProfile, bvh_dir: Path, out_csv_dir: Path, *, batch_size: int = 25, assets_dir: Path | None = None) -> None:
    """Batch-retarget all *.bvh files under bvh_dir using SOMA Retargeter + FlatFootConditioner."""
    orig_cwd = os.getcwd()
    os.chdir(soma_root)
    try:
        import newton
        import warp as wp
        import soma_retargeter.io.bvh as bvh_utils
        import soma_retargeter.io.csv as csv_utils
        import soma_retargeter.pipelines.soma_retargeting_pipeline as srp
        from soma_retargeter.robotics import robot_registry
        from soma_retargeter.utils import newton_utils
        from soma_retargeter.utils.space_conversion_utils import FacingDirectionType, SpaceConverter

        wp.config.log_level = getattr(wp, "LOG_WARNING", 30)
        robot_name = build_soma_robot_package(soma_root, profile, assets_dir=assets_dir)
        files = sorted(bvh_dir.rglob("*.bvh"), key=lambda p: p.stat().st_size, reverse=True)
        if not files:
            sys.exit(f"No .bvh files found under {bvh_dir}")

        entry = robot_registry.registry.get(robot_name)
        ret_cfg = json.loads((Path(entry.manifest_dir) / entry.retarget_configs["soma"]).read_text())
        sc_cfg = json.loads((Path(entry.manifest_dir) / ret_cfg["human_robot_scaler_config"]).read_text())

        skeleton, _ = bvh_utils.BVHImporter().create_skeleton(files[0])
        xform = SpaceConverter(FacingDirectionType.MUJOCO).transform(wp.transform_identity())
        pipe = srp.SomaRetargetingPipeline(skeleton, "soma", robot_name)
        jnames = newton_utils.get_filtered_joint_names(pipe.robot_builder, [newton.JointType.REVOLUTE])
        cond = FlatFootConditioner(pipe, skeleton, sc_cfg)

        out_csv_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for b in range(0, len(files), batch_size):
            batch = files[b : b + batch_size]
            anims, valid = [], []
            for f in batch:
                _, anim = bvh_utils.load_bvh(f, skeleton)
                if anim.skeleton.num_joints == skeleton.num_joints and anim.num_frames >= 60:
                    anims.append(anim)
                    valid.append(f)
            if not anims:
                continue
            pipe.clear()
            pipe.add_input_motions(anims, [xform] * len(anims), True)
            for i in range(len(valid)):
                pipe.input_targets[i], _ = cond(pipe.input_targets[i])
            for f, buf in zip(valid, pipe.execute()):
                csv_utils.save_csv(out_csv_dir / f"{f.stem}.csv", jnames, buf)
        print(f"[soma] retargeted {len(files)} BVH clips to {out_csv_dir} in {time.time() - t0:.1f}s")
    finally:
        os.chdir(orig_cwd)


def csv_to_backlash28(
    csv_path: Path,
    profile: RobotProfile,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    fps_in: float = 120.0,
    fps_out: float = 50.0,
    max_qd_deg: float = 215.0,
    lpf_hz: float = 4.0,
    fade_s: float = 0.30,
) -> tuple[dict[str, np.ndarray] | None, dict]:
    """Convert SOMA CSV (cm, deg Euler xyz, deg joints) to servo-safe grounded 50 Hz 28-DoF backlash .npz."""
    with csv_path.open() as f:
        rows = list(csv.reader(f))
    if len(rows) < 61:
        return None, dict(status="rejected", reason="too_short")
    head = rows[0]
    arr = np.asarray([[float(x) for x in r] for r in rows[1:] if r], dtype=np.float64)
    jnames_csv = head[7:]
    pos = arr[:, 1:4] / 100.0
    rot = R.from_euler("xyz", arr[:, 4:7], degrees=True)
    q_csv = np.deg2rad(arr[:, 7:])
    q = np.stack([q_csv[:, jnames_csv.index(jn)] for jn in J14], axis=1)

    g_z = rot.inv().apply(np.array([0.0, 0.0, -1.0]))[:, 2]
    max_tilt = float(np.degrees(np.arccos(np.clip(-g_z, -1.0, 1.0))).max())
    if max_tilt > 55.0:
        return None, dict(status="rejected", reason=f"tilt_{max_tilt:.0f}deg")

    yaw0 = float(rot[0].as_euler("ZYX")[0])
    rz0 = R.from_euler("z", -yaw0)
    rot = rz0 * rot
    pos = rz0.apply(pos - np.array([pos[0, 0], pos[0, 1], 0.0]))

    qd_deg = np.degrees(np.abs(np.gradient(q, 1.0 / fps_in, axis=0)))
    p95_qd = float(np.percentile(qd_deg.max(1), 95))
    speed_scale = min(1.0, max_qd_deg / max(p95_qd, 1e-6))
    if speed_scale < 0.42:
        return None, dict(status="rejected", reason=f"too_fast_scale_{speed_scale:.2f}")

    dur = (len(q) - 1) / (fps_in * speed_scale)
    t_in = np.linspace(0.0, dur, len(q))
    n_out = max(10, int(round(dur * fps_out)) + 1)
    t_out = np.linspace(0.0, dur, n_out)

    q_out = np.stack([np.interp(t_out, t_in, q[:, j]) for j in range(14)], 1)
    p_out = np.stack([np.interp(t_out, t_in, pos[:, j]) for j in range(3)], 1)
    r_out = Slerp(t_in, rot)(t_out)

    lim = joint_limits_14(model)
    q_out = np.clip(q_out, lim[:, 0], lim[:, 1])
    if n_out > 15:
        b, a = butter(3, lpf_hz / (0.5 * fps_out), btype="low")
        q_out = filtfilt(b, a, q_out, axis=0)
        p_out = filtfilt(b, a, p_out, axis=0)
    env = smoothstep(t_out / max(fade_s, 1e-4)) * (1.0 - smoothstep((t_out - (dur - fade_s)) / max(fade_s, 1e-4)))
    q_out = profile.home + env[:, None] * (q_out - profile.home)
    p_out[:, :2] *= env[:, None]
    r_out = R.from_rotvec(env[:, None] * r_out.as_rotvec())

    arrays, audit = ground_and_pack_28(model, data, profile, q_out, p_out, r_out, fps=fps_out)
    audit["status"] = "ok"
    audit["speed_scale"] = round(speed_scale, 3)
    return arrays, audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Flat-foot SOMA BVH retargeter & 50 Hz backlash28 packer.")
    ap.add_argument("--robot", default="microduck", choices=("microduck", "xgoduck_870g"))
    ap.add_argument("--bvh-dir", type=Path, default=None, help="Input directory of SOMA *.bvh files (requires --soma-root)")
    ap.add_argument("--soma-root", type=Path, default=None, help="Path to cloned NVIDIA/soma-retargeter")
    ap.add_argument("--csv-dir", type=Path, default=None, help="Input/intermediate directory for SOMA *.csv files")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for 50 Hz backlash28 .npz clips")
    ap.add_argument("--fps-in", type=float, default=120.0, help="BVH/CSV frame rate (default: 120.0)")
    ap.add_argument("--max-qd-deg", type=float, default=None, help="Peak joint speed cap in deg/s")
    ap.add_argument("--assets-dir", type=Path, default=None, help="Optional override path to robot STL meshes")
    args = ap.parse_args()

    profile = load_profile(args.robot)
    csv_dir = args.csv_dir or (args.out_dir / "csv")
    if args.bvh_dir is not None:
        if args.soma_root is None:
            ap.error("--bvh-dir requires --soma-root")
        run_bvh_retarget(args.soma_root, profile, args.bvh_dir, csv_dir, assets_dir=args.assets_dir)

    if csv_dir.exists() and any(csv_dir.glob("*.csv")):
        model = load_mujoco_model(profile, backlash=True, with_payload=True, assets_dir=args.assets_dir)
        data = mujoco.MjData(model)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        max_qd = float(args.max_qd_deg or profile.defaults.get("max_qd_deg", 215.0))
        for cp in sorted(csv_dir.glob("*.csv")):
            arrays, audit = csv_to_backlash28(cp, profile, model, data, fps_in=args.fps_in, max_qd_deg=max_qd)
            if arrays is None:
                print(f"  [SKIP] {cp.name}: {audit['reason']}")
                continue
            out_npz = args.out_dir / f"{cp.stem}_backlash28.npz"
            np.savez(out_npz, **arrays)
            out_npz.with_suffix(".json").write_text(json.dumps(audit, indent=2) + "\n")
            print(f"  [OK]   {out_npz.name}  {audit['seconds']}s  max_qd={audit['max_qd_deg']}deg/s")


if __name__ == "__main__":
    main()
