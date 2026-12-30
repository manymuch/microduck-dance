"""Simulation adapter for the YMCA dual-policy controller. No device I/O."""

import numpy as np
import onnxruntime as ort
from .trajectory import plan

PERIOD = 0.465125
START = (0.165 + 129 * PERIOD, 0.165 + 265 * PERIOD)


def mount(policy, specialist, cfg):
    """Overlay two stepping windows while keeping the performer's target clamp, scripted beak and LED clock."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(specialist), opts, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    for key in ["motion_sha256", "default_joint_pos", "joint_names"]:
        if not meta.get(key) or policy.meta.get(key) != meta.get(key):
            raise ValueError("incompatible step policy " + key)
    policy.step_session = session
    original_infer = policy.infer
    original_reset = policy.reset_action_filter
    par = [np.asarray(x, float) for x in cfg["params"]]
    assert len(par) == 2 and all(
        len(r) in (29, 35, 47, 59, 53, 83) and np.isfinite(r).all() and np.all(r[[3, 5]] > 0.1)
        for r in par
    )
    ids = np.arange(policy.n_frames)
    cache = [plan((ids * 0.02 - START[j]) / PERIOD, j, par[j], cfg["retreat"]) for j in range(2)]
    policy.active_specialist = None
    last = None
    blocked = None

    def reset():
        nonlocal last, blocked
        original_reset()
        policy.active_specialist = None
        blocked = None
        last = None

    def infer(grav, gyro_rad, angles_deg, vels_deg, *a, **kw):
        nonlocal last, blocked
        t = policy.song_time
        i = int(t > 100)
        u = t - START[i]
        p = par[i]
        b = u / PERIOD
        if last == i and 0.0 < b < 12.6:
            missed = policy._last_t is not None and t - policy._last_t >= cfg["gap"]
            risk = -float(grav[0]) - cfg["early"] * float(gyro_rad[1])
            if missed or (b > 5 and risk > np.deg2rad(cfg["limit"])):
                blocked = i
        if blocked != i and -p[6] <= u < 12 * PERIOD + p[7]:
            if last != i:
                policy.yaw_err = 0.0
            last = i
            policy.active_specialist = i
            obs = policy.build_obs(
                grav, gyro_rad, angles_deg, vels_deg, true_yaw_err=kw.get("true_yaw_err")
            )
            raw = policy.step_session.run(None, {"obs": obs})[0][0]
            k = policy.last_goal_frame
            delta = cache[i][k]
            act = np.asarray(raw + delta, dtype=np.float32)
            act[4] += p[13] * grav[0]
            act[13] -= p[13] * grav[0]
            if not np.isfinite(act).all():
                raise ValueError("nonfinite step target")
            policy.prev_action[:] = raw + p[10] * delta
            policy._act_filt[:] = act
            return act
        if last is not None:
            policy.yaw_err = 0.0
            last = None
        policy.active_specialist = None
        return original_infer(grav, gyro_rad, angles_deg, vels_deg, *a, **kw)

    policy.infer = infer
    policy.reset_action_filter = reset
