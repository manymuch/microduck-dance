#!/usr/bin/env python3
"""Self-contained runtime-exact CPU MuJoCo + BAM + backlash validation harness (nominal, REAL-LAT, fit32).

Runs the exact 50 Hz runtime SongDancePolicy (from runtime/song_dance.py) inside MuJoCo + BAM
electrical servo physics with configurable actuation latency, observation latency, gear backlash,
shared servo rail voltage sag, per-joint kp/friction perturbations, IMU mounting bias, and MCU loop stalls.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from duckdance.robot import (
    J14,
    MOTOR_IDS,
    MOTOR_TO_POLICY,
    POLICY_TO_MOTOR,
    REPO_ROOT,
    RobotProfile,
    load_mujoco_model,
    load_profile,
)

RUNTIME_DIR = REPO_ROOT / "runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

FRIC_FIELDS = ("friction_viscous", "friction_coulomb", "friction_stiction", "static_friction", "coulomb_friction")
JOINT_GROUPS = {
    "knee": ("left_knee", "right_knee"),
    "ankle": ("left_ankle", "right_ankle"),
    "hip_pitch": ("left_hip_pitch", "right_hip_pitch"),
    "hip_yr": ("left_hip_yaw", "right_hip_yaw", "left_hip_roll", "right_hip_roll"),
    "neck": ("neck_pitch",),
    "head_pitch": ("head_pitch",),
    "head_yr": ("head_yaw", "head_roll"),
}
GROUP_OF = {jn: g for g, names in JOINT_GROUPS.items() for jn in names}


class RailController:
    """BAM MujocoController wrapper adding per-joint kp/friction scaling and shared supply rail voltage sag."""

    def __init__(self, bm, servo_names: list[str], model, data, *, servo_cfg=None, sag=None, vin: float = 7.7):
        from bam.mujoco import MujocoController

        cfg = servo_cfg or {}
        kp_map, fr_map = cfg.get("kp", {}), cfg.get("fric", {})

        def pick(tab: dict, name: str) -> float:
            return float(tab.get(name, tab.get(GROUP_OF.get(name, "other"), tab.get("all", 1.0))))

        grouped: dict[tuple[float, float], list[str]] = {}
        for jn in servo_names:
            grouped.setdefault((pick(kp_map, jn), pick(fr_map, jn)), []).append(jn)

        self.ctrls = []
        self.by_joint = {}
        for (ks, fs), names in grouped.items():
            b = copy.deepcopy(bm)
            b.actuator.kp = bm.actuator.kp * ks
            b.actuator.vin = vin
            if fs != 1.0:
                for fn in FRIC_FIELDS:
                    p = getattr(b, fn, None)
                    if p is not None and hasattr(p, "value"):
                        p.value = p.value * fs
            c = MujocoController(b, names, model, data)
            self.ctrls.append(c)
            for jn in names:
                self.by_joint[jn] = c
        self.sag = sag
        self.data = data
        self._load = 0.0
        self.vtrace: list[float] = []

    def set_q_target(self, name: str, q_rad: float) -> None:
        self.by_joint[name].set_q_target(name, q_rad)

    def update(self) -> None:
        if self.sag:
            v = max(float(self.sag.get("vmin", 6.0)), float(self.sag["v0"]) - float(self.sag["gain"]) * self._load)
            for c in self.ctrls:
                c.model.actuator.vin = v
            self.vtrace.append(v)
        load = 0.0
        for c in self.ctrls:
            c.update()
            load += float(np.abs(self.data.ctrl[c.act_indexes]).sum())
        self._load = load

    def reset(self, qpos: np.ndarray) -> None:
        for c in self.ctrls:
            c.reset(qpos)
            act = getattr(c.model, "actuator", None)
            if act is not None:
                if hasattr(act, "reset"):
                    try:
                        act.reset(qpos[c.qpos_indexes])
                    except TypeError:
                        act.reset()
                if hasattr(act, "default_max_velocity") and getattr(act, "q_target_smooth", None) is None:
                    act.q_target_smooth = qpos[c.qpos_indexes].copy()
        self._load = 0.0


def _build_suite(name: str, profile: RobotProfile, max_dur_s: float) -> list[dict]:
    """Return a deterministic list of hardware-stress trial configs for the requested suite."""
    nom_vin = profile.bam_vin_nom
    nom_bl = profile.backlash_deg_nom
    t_clip = min(max_dur_s, 60.0)

    if name == "nominal":
        return [
            dict(
                case="NOM00", delay_steps=3, obs_delay=0, jvel_scale=1.0, jvel_extra_delay=0,
                backlash_deg_all=nom_bl, vin=nom_vin, sag=None, foot_friction=1.0,
                imu_bias_deg=(0.0, 0.0), obs_noise=False, stalls=[], t_end=t_clip, seed=0,
            ),
            dict(
                case="NOM01", delay_steps=4, obs_delay=0, jvel_scale=0.9, jvel_extra_delay=0,
                backlash_deg_all=nom_bl, vin=nom_vin - 0.3, sag=None, foot_friction=0.8,
                imu_bias_deg=(1.5, -1.0), obs_noise=False, stalls=[], t_end=t_clip, seed=1,
            ),
        ]

    if name == "reallat":
        rng = np.random.default_rng(20261206)
        cases = []
        for i in range(8):
            cases.append(
                dict(
                    case=f"RLAT{i:02d}",
                    delay_steps=int(rng.integers(6, 12)),
                    obs_delay=1,
                    jvel_scale=float(rng.uniform(0.6, 0.9)),
                    jvel_extra_delay=1,
                    backlash_deg_all=float(rng.uniform(max(1.0, nom_bl), max(2.0, nom_bl + 1.5))),
                    vin=float(rng.uniform(nom_vin - 0.6, nom_vin + 0.1)),
                    sag=dict(v0=nom_vin, gain=float(rng.uniform(0.10, 0.25)), vmin=6.0),
                    foot_friction=float(rng.uniform(0.6, 1.1)),
                    imu_bias_deg=(float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-2.0, 2.0))),
                    obs_noise=bool(i % 2 == 1),
                    stalls=[],
                    t_end=t_clip,
                    seed=100 + i,
                )
            )
        return cases

    if name in ("fit32", "full"):
        n_cases = 32 if name == "fit32" else 16
        seed = 20261209 if name == "fit32" else 20261210
        dur = t_clip if name == "fit32" else max_dur_s
        rng = np.random.default_rng(seed)
        cases = []
        for i in range(n_cases):
            k = float(rng.uniform(0.85, 1.05))
            servo = dict(
                kp={"all": k, "neck": 0.6 * k, "head_pitch": 0.6 * k, "right_knee": k * float(rng.uniform(0.7, 1.0))},
                fric={"right_knee": float(rng.uniform(1.0, 2.0))},
            )
            nst = int(rng.poisson(0.15 * dur))
            stalls = sorted((float(rng.uniform(1.0, dur)), float(rng.uniform(0.04, 0.095))) for _ in range(nst))
            cases.append(
                dict(
                    case=f"{'FIT' if name == 'fit32' else 'FITF'}{i:02d}",
                    delay_steps=int(rng.integers(10, 14)),
                    obs_delay=1,
                    jvel_scale=float(rng.uniform(0.75, 0.95)),
                    jvel_extra_delay=int(rng.integers(0, 2)),
                    backlash_deg_all=float(rng.uniform(2.5, 3.5)),
                    rk_backlash_deg=float(rng.uniform(3.0, 4.0)),
                    servo=servo,
                    vin=float(rng.uniform(nom_vin, nom_vin + 0.15)),
                    sag=dict(v0=float(rng.uniform(nom_vin, nom_vin + 0.15)), gain=float(rng.uniform(0.15, 0.35)), vmin=6.0),
                    foot_friction=float(rng.uniform(0.6, 1.0)),
                    imu_bias_deg=(float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.5, 1.5))),
                    obs_noise=bool(rng.random() < 0.5),
                    stalls=stalls,
                    t_end=dur,
                    seed=9000 + i,
                )
            )
        return cases

    raise ValueError(f"Unknown suite '{name}'. Choose from: nominal, reallat, fit32, full")


def run_trial(
    profile: RobotProfile,
    onnx_path: Path,
    motion_path: Path,
    cfg: dict,
    *,
    alpha: float = 0.15,
    clamp_json: Path | None = None,
    assets_dir: Path | None = None,
    check_hash: bool = False,
) -> dict:
    from bam.model import load_model
    import song_dance

    rng = np.random.default_rng(cfg.get("seed", 0))
    model = load_mujoco_model(
        profile,
        backlash=True,
        with_payload=True,
        add_floor=True,
        for_bam=True,
        backlash_deg_all=cfg.get("backlash_deg_all"),
        rk_backlash_deg=cfg.get("rk_backlash_deg"),
        foot_friction=cfg.get("foot_friction"),
        assets_dir=assets_dir,
    )
    model.opt.timestep = 0.005
    model.opt.iterations = 20
    model.opt.ls_iterations = 30
    data = mujoco.MjData(model)

    bm = load_model(str(profile.bam_json_path))
    bm.actuator.kp = profile.bam_kp_fw
    bm.actuator.vin = float(cfg.get("vin", profile.bam_vin_nom))

    # CRITICAL: construct BAM controller BEFORE setting initial qpos (MujocoController zeroes qpos on init)
    rail = RailController(bm, J14, model, data, servo_cfg=cfg.get("servo"), sag=cfg.get("sag"), vin=bm.actuator.vin)

    pol = song_dance.SongDancePolicy()
    ok, msg = pol.load(str(onnx_path), str(motion_path), check_hash=check_hash)
    if not ok:
        raise RuntimeError(f"Failed to load ONNX/motion: {msg}")
    pol.set_action_alphas(leg=alpha, head=alpha)

    if clamp_json is not None:
        cd = json.loads(clamp_json.read_text()).get("clamp_deg", {})
        lo = [float(cd[str(m)][0]) for m in MOTOR_IDS] + [-math.inf]
        hi = [float(cd[str(m)][1]) for m in MOTOR_IDS] + [math.inf]
        pol.set_clamp(lo, hi)

    mot = dict(np.load(motion_path))
    q_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in J14]
    b_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{jn}_backlash")] for jn in J14]
    v_adr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in J14]
    sid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    sid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

    # Initialize upright at HOME pose, then reset BAM actuator internal state (q_target_smooth)
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[2] = profile.stand_z
    data.qpos[3] = 1.0
    data.qpos[q_adr] = profile.home
    mujoco.mj_forward(model, data)
    rail.reset(data.qpos)

    # Set initial BAM targets to HOME
    for jn, qh in zip(J14, profile.home):
        rail.set_q_target(jn, float(qh))

    delay_steps = int(cfg.get("delay_steps", 3))
    act_q = collections.deque([profile.home.copy() for _ in range(delay_steps + 1)], maxlen=delay_steps + 1)

    obs_delay = int(cfg.get("obs_delay", 0))
    jvel_scale = float(cfg.get("jvel_scale", 1.0))
    jvel_extra = int(cfg.get("jvel_extra_delay", 0))
    o_q: collections.deque = collections.deque(maxlen=obs_delay + 1)
    qd_q: collections.deque = collections.deque(maxlen=obs_delay + jvel_extra + 1)

    bp, br = cfg.get("imu_bias_deg", (0.0, 0.0))
    r_imu_bias = R.from_euler("xy", [math.radians(br), math.radians(bp)])
    obs_noise = bool(cfg.get("obs_noise", False))
    stalls = list(cfg.get("stalls", []))

    t_end = min(float(cfg.get("t_end", pol.duration_s)), pol.duration_s)
    n_ticks = int(round(t_end * 50.0))
    dt_sub = 0.005
    substeps = 4

    fall_t = None
    fall_dir = None
    tilt_errs = []
    tgt_hist = []
    foot_lifts = [0, 0]
    last_tgt_rad = profile.home.copy()

    def in_stall(t_now: float) -> bool:
        return any(s0 <= t_now < s0 + sd for s0, sd in stalls)

    for tick in range(n_ticks):
        t_now = tick * 0.02
        rq = R.from_quat(data.qpos[[4, 5, 6, 3]])
        g_body = (r_imu_bias * rq.inv()).apply([0.0, 0.0, -1.0])
        gyro_body = (r_imu_bias * rq.inv()).apply(data.qvel[3:6])
        if obs_noise:
            g_body = g_body + rng.normal(0.0, 0.015, 3)
            g_body /= np.linalg.norm(g_body) + 1e-9
            gyro_body = gyro_body + rng.normal(0.0, 0.05, 3)

        q_enc_deg = np.degrees(data.qpos[q_adr] + data.qpos[b_adr])
        qd_deg = np.degrees(data.qvel[v_adr]) * jvel_scale
        q_motor_deg = q_enc_deg[MOTOR_TO_POLICY]
        qd_motor_deg = qd_deg[MOTOR_TO_POLICY]
        if obs_noise:
            q_motor_deg = q_motor_deg + rng.normal(0.0, 0.25, 14)

        o_q.append((g_body.astype(np.float32), gyro_body.astype(np.float32), q_motor_deg.tolist()))
        qd_q.append(qd_motor_deg.tolist())
        g_obs, gy_obs, ang_obs = o_q[0]
        vel_obs = qd_q[0]

        if not in_stall(t_now):
            pol.song_time = t_now
            act = pol.infer(g_obs, gy_obs, ang_obs, vel_obs)
            tgt_motor_deg = np.asarray(pol.action_to_deg(act), dtype=np.float64)[:14]
            tgt_hist.append(tgt_motor_deg)
            tgt_policy_deg = tgt_motor_deg[POLICY_TO_MOTOR]
            last_tgt_rad = np.radians(tgt_policy_deg)

        for _ in range(substeps):
            act_q.append(last_tgt_rad.copy())
            cmd = act_q[0]
            for jn, val in zip(J14, cmd):
                rail.set_q_target(jn, float(val))
            rail.update()
            mujoco.mj_step(model, data)

        # Tilt & fall check
        rq = R.from_quat(data.qpos[[4, 5, 6, 3]])
        g_true = rq.inv().apply([0.0, 0.0, -1.0])
        k_ref = min(tick, len(mot["root_quat_w"]) - 1)
        rr = R.from_quat(mot["root_quat_w"][k_ref][[1, 2, 3, 0]])
        g_ref = rr.inv().apply([0.0, 0.0, -1.0])
        tilt_errs.append(math.degrees(math.acos(float(np.clip(np.dot(g_true, g_ref), -1.0, 1.0)))))

        fl = max(0.0, float(data.site_xpos[sid_l, 2]) - profile.sole_site_offset)
        fr = max(0.0, float(data.site_xpos[sid_r, 2]) - profile.sole_site_offset)
        if max(fl, fr) >= 0.005:
            foot_lifts[0] += 1
        if max(fl, fr) >= 0.010:
            foot_lifts[1] += 1

        if g_true[2] > -0.5 or float(data.qpos[2]) < 0.055:
            fall_t = round(t_now, 2)
            pitch = math.degrees(math.atan2(g_true[0], -g_true[2]))
            roll = math.degrees(math.atan2(-g_true[1], -g_true[2]))
            fall_dir = (
                ("pitch_fwd" if pitch > 0 else "pitch_back")
                if abs(pitch) >= abs(roll)
                else ("roll_right" if roll > 0 else "roll_left")
            )
            break

    tg = np.asarray(tgt_hist) if tgt_hist else np.zeros((1, 14))
    te = np.asarray(tilt_errs) if tilt_errs else np.zeros(1)
    res = dict(
        case=cfg["case"],
        passed=fall_t is None,
        fall_t=fall_t,
        fall_dir=fall_dir,
        t_end=round(t_end, 2),
        tilt_err_deg=[round(float(np.median(te)), 2), round(float(np.percentile(te, 95)), 2), round(float(te.max()), 2)],
        foot_lift_ticks_5mm_10mm=foot_lifts,
        clamp_hits=int(pol.clamp_hits),
        tgt_range=[[round(float(tg[:, i].min()), 2), round(float(tg[:, i].max()), 2)] for i in range(14)],
    )
    if rail.vtrace:
        v = np.asarray(rail.vtrace)
        res["volt"] = [round(float(v.min()), 2), round(float(np.percentile(v, 5)), 2), round(float(np.median(v)), 2)]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate a 668D dance ONNX policy in CPU MuJoCo + BAM + backlash.")
    ap.add_argument("--robot", default="microduck", choices=("microduck", "xgoduck_870g"))
    ap.add_argument("--onnx", required=True, type=Path, help="Slim [1,668]->[1,14] ONNX policy")
    ap.add_argument("--motion", required=True, type=Path, help="Reference 50 Hz backlash28 .npz")
    ap.add_argument("--suite", default="reallat", choices=("nominal", "reallat", "fit32", "full"))
    ap.add_argument("--alpha", type=float, default=0.15, help="Action EMA alpha (default: 0.15)")
    ap.add_argument("--clamp", type=Path, default=None, help="Optional clamp_ranges.json")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    ap.add_argument("--assets-dir", type=Path, default=None, help="Optional override path to robot STL meshes")
    ap.add_argument("--check-hash", action="store_true", help="Enforce ONNX motion_sha256 check")
    args = ap.parse_args()

    profile = load_profile(args.robot)
    mot = np.load(args.motion)
    max_dur_s = (len(mot["joint_pos"]) - 1) / float(mot["fps"])
    suite_cfgs = _build_suite(args.suite, profile, max_dur_s)

    trials = []
    for cfg in suite_cfgs:
        r = run_trial(
            profile,
            args.onnx,
            args.motion,
            cfg,
            alpha=args.alpha,
            clamp_json=args.clamp,
            assets_dir=args.assets_dir,
            check_hash=args.check_hash,
        )
        trials.append(r)
        status = "PASS" if r["passed"] else f"FAIL@{r['fall_t']}s({r['fall_dir']})"
        print(f"  [{r['case']}] {status}  tilt_med={r['tilt_err_deg'][0]}deg  p95={r['tilt_err_deg'][1]}deg  clamp_hits={r['clamp_hits']}")

    n_pass = sum(1 for t in trials if t["passed"])
    summary = dict(
        robot=args.robot,
        onnx=str(args.onnx),
        motion=str(args.motion),
        suite=args.suite,
        passed=n_pass,
        total=len(trials),
        survival_rate=round(n_pass / max(len(trials), 1), 4),
        trials=trials,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"SUMMARY ({args.suite}): {n_pass}/{len(trials)} passed ({100.0 * summary['survival_rate']:.1f}%)")


if __name__ == "__main__":
    main()
