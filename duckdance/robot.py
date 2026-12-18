"""Robot profiles, MuJoCo model loader, sole grounding, and 28-DoF backlash packing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation as R

REPO_ROOT = Path(__file__).resolve().parent.parent
ROBOTS_DIR = REPO_ROOT / "robots"

J14 = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
IDX14 = {name: i for i, name in enumerate(J14)}
LEGS14 = [i for i, n in enumerate(J14) if n.startswith(("left_", "right_"))]
HEAD_STEADY14 = [IDX14["neck_pitch"], IDX14["head_pitch"], IDX14["head_roll"]]

MOTOR_IDS = [10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33]
MOTOR_TO_NAME = {
    10: "left_hip_yaw", 11: "left_hip_roll", 12: "left_hip_pitch", 13: "left_knee", 14: "left_ankle",
    20: "right_hip_yaw", 21: "right_hip_roll", 22: "right_hip_pitch", 23: "right_knee", 24: "right_ankle",
    30: "neck_pitch", 31: "head_pitch", 32: "head_yaw", 33: "head_roll",
}
POLICY_TO_MOTOR = [0, 1, 2, 3, 4, 10, 11, 12, 13, 5, 6, 7, 8, 9]
MOTOR_TO_POLICY = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 5, 6, 7, 8]


@dataclass
class RobotProfile:
    name: str
    display_name: str
    root_dir: Path
    xml_path: Path
    xml_backlash_path: Path
    bam_json_path: Path
    bam_kp_fw: float
    bam_vin_nom: float
    backlash_deg_nom: float
    stand_z: float
    sole_site_offset: float
    supermimic_clip_task: str
    supermimic_song_task: str
    soma_pkg_sub: str
    home: np.ndarray
    defaults: dict
    smooth_masks: dict
    payload: dict | None


def load_profile(name: str, robots_dir: Path | None = None) -> RobotProfile:
    rdir = (robots_dir or ROBOTS_DIR) / name
    pfile = rdir / "profile.yaml"
    if not pfile.exists():
        avail = sorted(p.name for p in (robots_dir or ROBOTS_DIR).iterdir() if (p / "profile.yaml").exists())
        raise FileNotFoundError(f"Unknown robot profile '{name}'. Available: {avail}")
    cfg = yaml.safe_load(pfile.read_text())
    home = np.array([float(cfg["home_14"][j]) for j in J14], dtype=np.float64)
    return RobotProfile(
        name=cfg["name"],
        display_name=cfg["display_name"],
        root_dir=rdir,
        xml_path=rdir / cfg["xml"],
        xml_backlash_path=rdir / cfg["xml_backlash"],
        bam_json_path=rdir / cfg["bam_json"],
        bam_kp_fw=float(cfg["bam_kp_fw"]),
        bam_vin_nom=float(cfg["bam_vin_nom"]),
        backlash_deg_nom=float(cfg["backlash_deg_nom"]),
        stand_z=float(cfg["stand_z"]),
        sole_site_offset=float(cfg["sole_site_offset"]),
        supermimic_clip_task=cfg["supermimic_clip_task"],
        supermimic_song_task=cfg["supermimic_song_task"],
        soma_pkg_sub=cfg["soma_pkg_sub"],
        home=home,
        defaults=dict(cfg.get("defaults", {})),
        smooth_masks=dict(cfg.get("smooth_masks", {})),
        payload=cfg.get("payload"),
    )


def load_mujoco_model(
    profile: RobotProfile,
    *,
    backlash: bool = True,
    with_payload: bool = True,
    add_floor: bool = False,
    for_bam: bool = False,
    backlash_deg_all: float | None = None,
    rk_backlash_deg: float | None = None,
    foot_friction: float | None = None,
    assets_dir: Path | None = None,
) -> mujoco.MjModel:
    xml = profile.xml_backlash_path if backlash else profile.xml_path
    mesh_dir = Path(assets_dir) if assets_dir is not None else (profile.root_dir / "assets")
    if not mesh_dir.exists():
        raise FileNotFoundError(
            f"Missing STL meshes at {mesh_dir}. "
            "Run scripts/bootstrap.sh (or copy official robot STLs into robots/<robot>/assets/)."
        )
    spec = mujoco.MjSpec.from_file(str(xml))
    if assets_dir is not None:
        spec.meshdir = str(mesh_dir)
    fric = float(foot_friction) if foot_friction is not None else 1.0
    for geom in spec.geoms:
        if geom.name in ("left_foot_collision", "right_foot_collision"):
            geom.contype = 1
            geom.conaffinity = 1
            geom.condim = 3
            geom.priority = 1
            geom.friction = [fric, 0.005, 0.0001]
        elif geom.name != "floor":
            geom.contype = 0
            geom.conaffinity = 0
    if add_floor and not any(g.name == "floor" for g in spec.geoms):
        fl = spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[5.0, 5.0, 0.1],
            pos=[0.0, 0.0, 0.0],
            friction=[fric, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
            condim=3,
        )
        fl.rgba = [0.8, 0.8, 0.8, 1.0]
    if with_payload and profile.payload:
        for pname, pcfg in profile.payload.items():
            parent = next((b for b in spec.bodies if b.name == pcfg["body"]), None)
            if parent is None:
                continue
            body = parent.add_body(name=pname, pos=pcfg["pos"])
            sx, sy, sz = pcfg["size"]
            m_val = float(pcfg["mass"])
            body.mass = m_val
            body.inertia = [
                m_val / 12.0 * (sy * sy + sz * sz),
                m_val / 12.0 * (sx * sx + sz * sz),
                m_val / 12.0 * (sx * sx + sy * sy),
            ]
            body.explicitinertial = True
    if for_bam:
        from bam.model import load_model

        bm = load_model(str(profile.bam_json_path))
        bm.actuator.kp = profile.bam_kp_fw
        bm.actuator.vin = profile.bam_vin_nom
        arm = float(bm.actuator.get_extra_inertia())
        flim = float(8.0 * bm.kt.value / bm.R.value)
        servo_names = {
            j.name
            for j in spec.joints
            if j.name and not j.name.startswith("passive_") and j.type == mujoco.mjtJoint.mjJNT_HINGE
        }
        for act in spec.actuators:
            tgt = act.target if isinstance(act.target, str) else getattr(act.target, "name", "")
            if tgt in servo_names:
                act.set_to_motor()
                act.forcelimited = True
                act.forcerange = [-flim, flim]
                act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for j in spec.joints:
            if j.name in servo_names:
                j.armature = arm
                j.damping = np.zeros((3, 1))
                j.frictionloss = 0.0
        spec.option.timestep = 0.005
        spec.option.iterations = 20
        spec.option.ls_iterations = 30
    model = spec.compile()
    if backlash and backlash_deg_all is not None:
        rad = math.radians(backlash_deg_all)
        for jn in J14:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{jn}_backlash")
            if jid >= 0:
                model.jnt_range[jid] = [-rad, rad]
    if backlash and rk_backlash_deg is not None:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "passive_right_knee_backlash")
        if jid >= 0:
            rad = math.radians(rk_backlash_deg)
            model.jnt_range[jid] = [-rad, rad]
    if foot_friction is not None:
        for gn in ("left_foot_collision", "right_foot_collision"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
            if gid >= 0:
                model.geom_friction[gid, 0] = float(foot_friction)
    return model


def joint_limits_14(model: mujoco.MjModel, margin_frac: float = 0.06) -> np.ndarray:
    lim = []
    for jn in J14:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        lo, hi = model.jnt_range[jid]
        m = margin_frac * (hi - lo)
        lim.append((lo + m, hi - m))
    return np.asarray(lim, dtype=np.float64)


def smoothstep(u: np.ndarray | float) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def flat_root_orientations(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    profile: RobotProfile,
    q14: np.ndarray,
    yaw_ref: np.ndarray,
) -> tuple[R, np.ndarray]:
    """Compute feet-flat root orientation R = Rz(yaw_ref) * avg_tilt(F0 * F(q)^-1)."""
    sid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    sid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in J14]

    def foot_rots(qq: np.ndarray) -> tuple[R, R]:
        fl, fr = [], []
        for k in range(len(qq)):
            data.qpos[:] = 0.0
            data.qpos[3] = 1.0
            data.qpos[2] = profile.stand_z
            data.qpos[adr] = qq[k]
            mujoco.mj_kinematics(model, data)
            fl.append(data.site_xmat[sid_l].reshape(3, 3).copy())
            fr.append(data.site_xmat[sid_r].reshape(3, 3).copy())
        return R.from_matrix(np.asarray(fl)), R.from_matrix(np.asarray(fr))

    def tilt_only(rm: R) -> R:
        yz = rm.as_euler("ZYX")[:, 0]
        return R.from_euler("z", -yz[:, None]) * rm

    f0l, f0r = foot_rots(profile.home[None])
    fl, fr = foot_rots(q14)
    tl = tilt_only(f0l * fl.inv())
    tr = tilt_only(f0r * fr.inv())
    avg = R.from_rotvec(0.5 * (tl.as_rotvec() + tr.as_rotvec()))
    return R.from_euler("z", yaw_ref[:, None]) * avg, (tl.inv() * tr).magnitude()


def ground_and_pack_28(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    profile: RobotProfile,
    q14: np.ndarray,
    pos: np.ndarray,
    rot: R,
    fps: float = 50.0,
) -> tuple[dict[str, np.ndarray], dict]:
    """Sole-ground root z, compute continuous wxyz quats & velocities, and expand 14 -> 28 backlash format."""
    n = len(q14)
    pos = pos.copy()
    quat = rot.as_quat()[:, [3, 0, 1, 2]]
    sid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    sid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in J14]

    feet = np.zeros((n, 2), dtype=np.float64)
    for k in range(n):
        data.qpos[:] = 0.0
        data.qpos[0:3] = pos[k]
        data.qpos[3:7] = quat[k]
        data.qpos[adr] = q14[k]
        mujoco.mj_kinematics(model, data)
        feet[k] = data.site_xpos[sid_l, 2], data.site_xpos[sid_r, 2]
    lift = uniform_filter1d(profile.sole_site_offset - feet.min(1), 5)
    pos[:, 2] += lift
    feet += lift[:, None]

    # Measure static CoM X margin over mid-foot in grounded poses
    com_x_rel = np.zeros(n, dtype=np.float64)
    for k in range(n):
        data.qpos[:] = 0.0
        data.qpos[0:3] = pos[k]
        data.qpos[3:7] = quat[k]
        data.qpos[adr] = q14[k]
        mujoco.mj_forward(model, data)
        mid_x = 0.5 * (data.site_xpos[sid_l, 0] + data.site_xpos[sid_r, 0])
        com_x_rel[k] = data.subtree_com[1, 0] - mid_x

    for k in range(1, n):
        if np.dot(quat[k - 1], quat[k]) < 0.0:
            quat[k] = -quat[k]

    dt = 1.0 / fps
    lin_vel = np.gradient(pos, dt, axis=0)
    ang_vel = np.zeros_like(pos)
    ang_vel[:-1] = (rot[1:] * rot[:-1].inv()).as_rotvec() / dt
    ang_vel[-1] = ang_vel[-2]
    qd14 = np.gradient(q14, dt, axis=0)

    hinges = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    jpos28 = np.zeros((n, len(hinges)), dtype=np.float32)
    jvel28 = np.zeros((n, len(hinges)), dtype=np.float32)
    for col, hn in enumerate(hinges):
        if hn in IDX14:
            jpos28[:, col] = q14[:, IDX14[hn]]
            jvel28[:, col] = qd14[:, IDX14[hn]]

    arrays = dict(
        fps=np.array(fps, dtype=np.float32),
        joint_names=np.array(hinges),
        root_pos_w=pos.astype(np.float32),
        root_quat_w=quat.astype(np.float32),
        root_lin_vel_w=lin_vel.astype(np.float32),
        root_ang_vel_w=ang_vel.astype(np.float32),
        joint_pos=jpos28,
        joint_vel=jvel28,
    )
    qdd = np.degrees(np.abs(qd14))
    g_b = rot.inv().apply([0.0, 0.0, -1.0])
    pitch = np.degrees(np.arctan2(g_b[:, 0], -g_b[:, 2]))
    roll = np.degrees(np.arctan2(-g_b[:, 1], -g_b[:, 2]))
    yaw = np.degrees(np.unwrap(rot.as_euler("ZYX")[:, 0]))
    audit = dict(
        robot=profile.name,
        frames=n,
        seconds=round(n / fps, 3),
        fps=fps,
        max_qd_deg=round(float(qdd.max()), 2),
        p99_qd_deg=round(float(np.percentile(qdd.max(1), 99)), 2),
        z_mm=[round(float(pos[:, 2].min() * 1e3), 2), round(float(pos[:, 2].max() * 1e3), 2)],
        com_x_over_midfoot_mm=[
            round(float(np.percentile(com_x_rel, 5) * 1e3), 2),
            round(float(np.median(com_x_rel) * 1e3), 2),
            round(float(np.percentile(com_x_rel, 95) * 1e3), 2),
        ],
        pitch_deg=[round(float(pitch.min()), 2), round(float(pitch.max()), 2)],
        roll_deg=[round(float(roll.min()), 2), round(float(roll.max()), 2)],
        yaw_deg=[round(float(yaw.min()), 2), round(float(yaw.max()), 2)],
        foot_lift_max_mm=round(float((feet.max(1) - profile.sole_site_offset).max() * 1e3), 2),
        per_joint_peak_qd_deg={jn: round(float(qdd[:, i].max()), 2) for i, jn in enumerate(J14)},
        per_joint_span_deg={jn: round(float(np.degrees(np.ptp(q14[:, i]))), 2) for i, jn in enumerate(J14)},
    )
    return arrays, audit
