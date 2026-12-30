"""YMCA derivative control for the rebuilt walking-foot robot.

The actor's raw history, choreography, per-joint clamps and step fallback stay
in the original modules. Travel corrections are precomputed in policy order.
This module has no clock of its own and cannot request torque or a mode change.
"""

from pathlib import Path
import math
import numpy as np

ORDER = [0, 1, 2, 3, 4, 10, 11, 12, 13, 5, 6, 7, 8, 9]
GROUP = [0, 1, 2, 3, 4, 5, 5, 5, 5, 0, 1, 2, 3, 4]
PERIOD = 0.465125
ORIGINS = (0.165 + 129 * PERIOD, 0.165 + 265 * PERIOD)
LOW, HIGH = ORIGINS[1] - 1.45, ORIGINS[1] + 12 * PERIOD + 0.72


def mount(policy):
    with np.load(
        Path(__file__).resolve().parents[1] / "motion/control.npz", allow_pickle=False
    ) as data:
        ref, offset, v, main = (data[k] for k in ("trajectory", "offset", "limits", "main"))
    if (
        v.shape not in ((23,), (35,))
        or main.shape not in ((0,), (17,), (23,), (24,), (25,))
        or ref.ndim != 2
        or ref.shape[1] != 33
        or offset.shape != (len(ref), 14)
        or not all(np.isfinite(x).all() for x in (ref, offset, v, main))
        or not np.array_equal(np.diff(ref[:, 0]), np.ones(len(ref) - 1))
        or ref[0, 0] > round(50 * LOW)
        or ref[-1, 0] < round(50 * HIGH)
        or policy.n_frames != 11410
        or not hasattr(policy, "active_specialist")
    ):
        raise ValueError("YMCA control data incompatible with the mounted performer")

    original = policy.infer
    clear = policy.reset_action_filter
    first = int(ref[0, 0])
    home = np.radians(policy.home_deg).astype(float)
    center = ref[:, 5:19] - home
    weight, alpha, follow = v[:6][GROUP], v[6:12][GROUP], v[12:18][GROUP]
    filtered = last = None
    trend = 0.0

    def reset():
        nonlocal filtered, last, trend
        clear()
        filtered = last = None
        trend = 0.0

    def infer(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs):
        nonlocal filtered, last, trend
        act = original(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs)
        t = policy.song_time
        if not LOW <= t < HIGH or policy.active_specialist != 1:
            return act
        i = policy.last_goal_frame - first
        state = ref[i]
        q = np.radians(np.asarray(angles_deg)[ORDER])
        fade = min(1.0, (t - LOW) * 3.0, (HIGH - t) * 3.0)
        pitch = grav[0] - state[1] + 0.04 * (gyro_rad[1] - state[3])
        roll = grav[1] - state[2] - 0.04 * (gyro_rad[0] + state[4])
        correction = weight * (center[i] - act) + follow * (state[19:33] - q) + offset[i]
        correction[1] += v[18] * roll
        correction[10] += v[18] * roll
        correction[2] += v[19] * pitch
        correction[11] -= v[19] * pitch
        correction[4] += v[20] * pitch
        correction[13] -= v[20] * pitch
        correction[5] += v[21] * pitch
        correction[0] += v[22] * roll
        correction[9] += v[22] * roll
        if len(v) == 35:
            # Load-dependent pitch lag relative to successful trajectories.
            beat = (t - ORIGINS[1]) / PERIOD
            trend += 0.18 * (pitch - trend)
            lead = max(-0.040, min(0.090, trend))
            pos = max(0.0, lead - 0.012)
            reverse = max(0.0, min(1.0, beat - 4.6))
            hip = v[23] * lead + v[24] * pos + v[25] * pos * reverse
            knee = v[26] * lead + v[27] * pos
            ankle = v[28] * lead + v[29] * pos + v[30] * pos * reverse
            lateral = v[31] * pos
            for leg in (0, 1):
                base, sign = 9 * leg, 1 - 2 * leg
                swing = max(0.0, math.cos(math.pi * (beat - leg - 0.52))) ** 2
                lift = (v[32] * lead + v[33] * pos) * swing
                correction[base + 1] += sign * lateral * swing
                correction[base + 2] += sign * (hip + 0.70 * lift)
                correction[base + 3] += sign * (knee + lift)
                correction[base + 4] += sign * (ankle + 0.29 * lift)
            correction[5] += v[34] * lead
        act = act + fade * np.clip(correction, -0.122, 0.122)
        if last is not None and 0 < t - last < 0.081:
            act += fade * alpha * (filtered - act)
        if not np.isfinite(act).all():
            raise ValueError("Nonfinite YMCA control target")
        filtered, last = act, t
        policy._act_filt[:] = act
        return act

    policy.infer = infer
    policy.reset_action_filter = reset
    bind_idle(policy)
    if len(main):
        mount_main(policy, main)
    with np.load(
        Path(__file__).resolve().parents[1] / "motion/control.npz", allow_pickle=False
    ) as table:
        mount_landing(policy, ref, table)
        mount_observer(policy, table["observer"])
    _mount_groove(policy)
    _mount_march_return(policy)
    _mount_chorus(policy)
    _mount_balance(policy)
    _mount_neck(policy)


def mount_main(policy, params):
    original = policy.infer
    clear = policy.reset_action_filter
    home = np.radians(policy.home_deg)
    lo, hi = np.radians(policy.clamp_lo[ORDER]), np.radians(policy.clamp_hi[ORDER])
    alpha, follow = params[:6][GROUP], params[6:12][GROUP]
    yaw_deg, kr, kl, slew, entry = params[12:17]
    bias = np.radians(params[17:22]) if len(params) >= 23 else None
    residual = np.zeros(14)
    age = 0.0
    last = tip = None

    def reset():
        nonlocal last, tip, age
        clear()
        last = tip = None
        age = 0.0
        residual.fill(0.0)

    def infer(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs):
        nonlocal last, tip, age
        act = original(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs)
        t = policy.song_time
        if t >= policy.steady_end:
            return act
        weight = 1.0
        # The original actor owns each boundary. Fade before March and Travel.
        for origin in ORIGINS:
            u = t - origin
            after = params[23] if len(params) >= 24 else 0.72
            weight = min(weight, max(0.0, -u - 1.45, u - 12 * PERIOD - after) * 2.5)
        if len(params) == 25:
            # The travel actor and release are sensitive to an extra lag.
            weight = min(weight, max(0.0, 120.4 - t, t - 133.4))
        if not weight:
            residual.fill(0.0)
            last, tip = t, act + home
            return act
        q = np.radians(np.asarray(angles_deg)[ORDER])
        if last is None or t <= last or t - last > 0.080:
            last, tip, age = t - 0.02, q.copy(), 0.0
            residual.fill(0.0)
        age += t - last
        target = act + home
        residual[:] += 0.09 * (np.clip(q - tip, -0.18, 0.18) - residual)
        adj = target + weight * follow * residual
        adj[12] -= weight * kr * np.clip(target[12] + 0.13, 0.0, 0.19)
        adj[3] -= weight * kl * np.clip(target[3] - 0.02, 0.0, 0.19)
        if bias is not None:
            off = bias * (weight * min(1.0, age * 2.0, max(0.0, params[22] - t)))
            adj[:5] += off
            adj[9:] += off
        if yaw_deg > 0:
            cap = yaw_deg * (math.pi / 180)
            adj[9] += weight * min(0.0, cap - adj[9])
            adj[0] += weight * max(0.0, -cap - adj[0])
        adj += weight * alpha * (tip - adj)
        if slew > 0:
            change = adj - tip
            limit = math.radians(slew)
            adj += weight * (np.clip(change, -limit, limit) - change)
        if age < entry:
            adj += weight * (1.0 - age / entry) * (tip - adj)
        if not np.isfinite(adj).all():
            raise ValueError("Nonfinite YMCA main target")
        tip, last = np.clip(adj, lo, hi), t
        return (tip - home).astype(np.float32)

    policy.reset_action_filter = reset
    policy.infer = infer


from collections import deque


def bind_idle(policy):
    observe, reset, infer = policy.observe_idle, policy.reset_action_filter, policy.infer
    recent = deque(maxlen=40)
    policy.idle_samples = recent
    consumed = False

    def sample(grav, gyro_rad, *args, **kwargs):
        nonlocal consumed
        # Some Walk overlays call the song actor only inside the step windows.
        # A cancelled intro can therefore end before the actor's first inference.
        if consumed:
            recent.clear()
            consumed = False
        try:
            row = (*grav, *gyro_rad)
            valid = len(grav) == len(gyro_rad) == 3 and all(math.isfinite(x) for x in row)
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            recent.clear()
            return
        result = observe(grav, gyro_rad, *args, **kwargs)
        recent.append(row)
        return result

    def start():
        nonlocal consumed
        consumed = True
        reset()
        policy.stationary_bias_z = None
        if len(recent) < recent.maxlen:
            return
        x = np.asarray(recent, dtype=float)
        if not np.isfinite(x).all():
            return
        g, w = x[:, :3], x[:, 3:]
        if (
            np.any(g[:, 2] > -0.97)
            or np.max(np.ptp(g, axis=0)) > 0.04
            or np.max(np.linalg.norm(w, axis=1)) > 0.16
            or np.max(np.std(w[:, :2], axis=0)) > 0.047
        ):
            return
        yaw = -np.sum(g * w, axis=1)
        bias = float(np.mean(yaw))
        # Require a sustained discrepancy larger than the normal idle clamp.
        # Keep the existing bound if the last stationary interval is ambiguous.
        if (
            0.012 <= abs(bias) <= 0.05
            and np.std(yaw) <= 0.009
            and abs(bias - policy.idle_bias_z) <= 0.009
        ):
            policy.gyro_bias_z = bias
            policy.stationary_bias_z = bias

    def run(*args, **kwargs):
        if recent:
            recent.clear()
        return infer(*args, **kwargs)

    policy.observe_idle = sample
    policy.reset_action_filter = start
    policy.infer = run


"""Phase-local residual for the YMCA stepping specialist.

Append to control.py when preparing a release. The sensor feedback uses a
linearized relative-foot map from the rebuilt 878 g rigid-body model. Signals
are finite and bounded before application. All actor commands still pass
through the standard performer joint limits and safety checks.
"""


def _smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _limit(x, limit):
    return min(limit, max(-limit, x))


def mount_landing(policy, ref, data):
    geometry = data["geometry"]
    v = data["placement"]
    trim = data["trim"]
    tau, end = data["periods"]
    if (
        geometry.shape != (len(ref), 3, 17)
        or v.shape != (27,)
        or trim.shape != (policy.n_frames, 14)
        or not all(np.isfinite(x).all() for x in (geometry, v, trim))
        or np.max(np.abs(trim)) > math.radians(5.01)
        or not 5.0 <= tau <= 125.0
        or not 0.0 <= end <= 500.0
    ):
        raise ValueError("Invalid dance landing controller")
    policy.YAW_TAU_S = float(tau)
    policy.steady_end = float(end)
    original = policy.infer
    reset0 = policy.reset_action_filter
    first = int(ref[0, 0])
    prev = None
    step = -1
    ax = az = dx = dz = pitch = roll = start_x = 0.0
    latch = np.zeros((2, 4))
    output = np.zeros(14)

    def reset():
        nonlocal prev, step
        reset0()
        prev, step = None, -1
        latch.fill(0.0)
        output.fill(0.0)

    def place(t, grav, gyro, angles):
        nonlocal prev, step, ax, az, dx, dz, pitch, roll, start_x
        i = policy.last_goal_frame - first
        b = (t - ORIGINS[1]) / PERIOD
        q = np.radians(np.asarray(angles)[ORDER])
        jac = geometry[i]
        x, y, z = jac[:, 2:16] @ q + jac[:, 0] * grav[0] + jac[:, 1] * grav[1] + jac[:, 16]
        # Relative pitch and roll with a short angular-velocity lead.
        p = (grav[0] - ref[i, 1] + 0.04 * (gyro[1] - ref[i, 3])) * 57.295779513
        r = (grav[1] - ref[i, 2] - 0.04 * (gyro[0] + ref[i, 4])) * 57.295779513
        if prev is None or t <= prev or t - prev > 0.08001:
            dx = dz = pitch = roll = 0.0
            ax, az = x, z
            step = -1
            latch.fill(0.0)
            output.fill(0.0)
        dx = 0.72 * dx + 0.28 * (x - ax)
        dz = 0.72 * dz + 0.28 * (z - az)
        ax, az = x, z
        pitch += 0.18 * (p - pitch)
        roll += 0.18 * (r - roll)
        prev = t
        if b < -0.18:
            return 0.0
        j = min(11, max(0, int(b + 0.015)))
        if j != step:
            start_x, step = x, j
        side = j % 2
        s = 1 - 2 * side
        phase = b - j
        direction = 1 if j < 6 else -1
        excess, lean = _limit(pitch, 5.0), _limit(roll, 5.0)
        # Hold the placement correction through touchdown and load transfer.
        if phase < 0.86:
            reach = (
                v[0] + v[1] * direction + v[2] * s + v[3] * (j % 6 == 0) + v[4] * (j % 6 == 5)
            ) * direction
            reach -= (
                v[5] * _limit(s * x, 15.0)
                + v[6] * _limit(s * (x - start_x), 13.0)
                + v[7] * _limit(s * dx, 4.0)
            )
            reach += v[8] * excess + v[9] * lean * s + v[10] * _limit(s * z, 10.0)
            lift = v[11] + v[12] * direction + v[13] * s + v[14] * (j == 2) + v[15] * (j == 7)
            lift -= v[16] * _limit(s * z, 7.0) + v[17] * _limit(s * dz, 3.0)
            lift += v[18] * lean * s + v[19] * excess
            bank = v[20] + v[21] * lean * s + v[22] * _limit(s * y, 10.0) + v[23] * excess
            turn = v[24] + v[25] * lean * s + v[26] * excess
            latch[side] = _limit(reach, 4.0), _limit(lift, 5.0), _limit(bank, 3.0), _limit(turn, 2.5)
        target = np.zeros(14)
        for leg in (0, 1):
            sign, k = 1 - 2 * leg, 9 * leg
            a = phase + (leg != side)
            reach, lift, bank, turn = latch[leg]
            mag = _smoothstep((a - 0.21) * 3.2) * _smoothstep((1.57 - a) * 1.70)
            forward = reach * mag
            height = lift * _smoothstep((a - 0.14) * 3.2) * _smoothstep((0.99 - a) * 2.3)
            target[k] = sign * turn * mag
            target[k + 1] = sign * bank * mag
            target[k + 2] = sign * (0.70 * height - forward)
            target[k + 3] = sign * (height + 0.28 * forward)
            target[k + 4] = sign * (0.29 * height + 1.12 * forward)
        target *= _smoothstep((12.25 - b) / 0.38)
        output[:] += 0.51 * (target - output)
        return np.radians(output)

    def infer(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs):
        act = original(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs)
        t = policy.song_time
        if policy.active_specialist is not None:
            if policy.active_specialist == 1 and LOW <= t < HIGH:
                act = act + place(t, grav, gyro_rad, angles_deg)
            act = act + trim[policy.last_goal_frame]
            if not np.isfinite(act).all():
                raise ValueError("Invalid YMCA specialist target")
            policy._act_filt[:] = act
        if t <= end - 4.0:
            return act
        if t >= end:
            return policy._act_filt.copy()
        f = (end - t) * 0.25
        return f * act + (1.0 - f) * policy._act_filt

    policy.reset_action_filter = reset
    policy.infer = infer


def mount_observer(policy, params):
    """Project joint angles briefly if their recent response to commands indicates added lag."""
    if params.shape != (27,) or not np.isfinite(params).all():
        raise ValueError("Invalid dance response profile")
    weights = params[:23]
    offset, limit, gain_ms, mix = params[23:]
    if (
        not 0.5 <= limit <= 8.0
        or not 0.0 <= gain_ms <= 16.0
        or not 0.0 <= mix <= 1.0
        or np.abs(params).max() > 20.0
    ):
        raise ValueError("Out-of-bounds dance response parameters")
    build0, reset0 = policy.build_obs, policy.reset_action_filter
    joint = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
    home = np.asarray(policy.home_deg)[joint]
    lo, hi = policy.clamp_lo[:10], policy.clamp_hi[:10]
    previous = targets = measurements = energy = None
    frames = 0

    def build(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs):
        nonlocal previous, targets, measurements, energy, frames
        t = policy.song_time
        if 120.65 <= t < 130.74:
            q = np.asarray(angles_deg, dtype=float)
            v = np.asarray(vels_deg, dtype=float)
            u = np.clip(np.degrees(policy._act_filt[joint]) + home, lo, hi)
            if previous is None or not 0.009 < t - previous < 0.081:
                targets = np.tile(u, (10, 1))
                measurements = np.tile(q, (4, 1))
                energy = np.ones(23)
                frames = 0
            dt = t - previous if previous is not None else 0.02
            previous = t
            targets[1:] = targets[:-1]
            targets[0] = u
            measurements[1:] = measurements[:-1]
            measurements[0] = q
            # Compare the last 60 ms of leg motion with seven lags of the sent
            # targets. Preserve the same angle, velocity and servo ordering.
            du = targets[:7] - targets[3:]
            dq = measurements[0, :10] - measurements[3, :10]
            values = np.empty(23)
            values[:7] = np.sum((du - dq) ** 2, axis=1)
            values[7:14] = np.sum((du - v[:10] * 0.06) ** 2, axis=1)
            values[14:21] = np.sum((targets[:7] - q[:10]) ** 2, axis=1)
            values[21:] = np.dot(dq, dq), np.dot(du[0], du[0])
            energy += 0.104 * (values - energy)
            frames += 1
            if frames >= 16 and 121.85 <= t < 130.68:
                score = np.dot(weights, np.log(energy + 1.0)) + offset
                prob = float(np.clip((score + limit) / (limit * 2.0), 0.0, 1.0))
                fade = max(0.0, min(1.0, (t - 121.85) * 2.0, (130.68 - t) * 2.0))
                velocity = (1.0 - mix) * v + mix * (q - measurements[1]) / dt
                # The correction affects only the policy observation. All guard
                # and ownership decisions continue using the original sensors.
                angles_deg = q + np.clip(fade * prob * gain_ms * 0.001 * velocity, -4.0, 4.0)
        return build0(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs)

    def reset():
        nonlocal previous, targets, measurements, energy, frames
        reset0()
        previous = targets = measurements = energy = None
        frames = 0

    policy.build_obs = build
    policy.reset_action_filter = reset


def _soften_phrases(policy):
    """Shape the stored groove and bow targets once. Leave live IMU feedback untouched."""
    if (
        policy._content.shape != (11410, 56)
        or policy.fps != 50
        or policy._ref_tilt.shape != (11410, 3, 3)
    ):
        raise ValueError("Unexpected YMCA reference layout")

    t = np.arange(policy.n_frames, dtype=np.float64) / policy.fps

    def fade(lo, hi):
        u = np.clip((t - lo) / (hi - lo), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def window(lo, hi, ramp):
        return fade(lo, lo + ramp) * (1.0 - fade(hi - ramp, hi))

    # The step actor reads the current frame plus 9 future frames at 100 ms.
    # Exclude that whole span, along with the opening and return to Walk.
    body = window(21.1, 224.0, 3.0)
    body *= 1.0 - window(56.85, 69.15, 1.65)
    body *= 1.0 - window(119.1, 133.55, 1.65)
    deep = np.maximum.reduce(
        [
            window(lo, hi, 1.0)
            for lo, hi in ((32.0, 37.8), (96.3, 101.2), (107.1, 112.5), (155.0, 160.8))
        ]
    )
    reduction = body * (0.2 + 0.24 * deep)
    mix = body * 0.71
    active = body > 0.0

    def centered(values, radius):
        # Symmetric kernels smooth the planned motion without delaying the beat.
        h = np.hanning(2 * radius + 1)
        h /= h.sum()
        if values.ndim == 1:
            return np.convolve(values, h, mode="same")
        return np.column_stack([np.convolve(c, h, mode="same") for c in values.T])

    # Rebuild Ry(pitch) @ Rx(roll) to preserve valid rotations and the separate yaw path.
    rotation = policy._ref_tilt
    pitch = np.arctan2(-rotation[:, 2, 0], rotation[:, 0, 0])
    roll = np.arctan2(-rotation[:, 1, 2], rotation[:, 1, 1])
    pitch += mix * (centered(pitch, 13) - pitch)
    pitch *= 1.0 - reduction
    roll += mix * (centered(roll, 13) - roll)
    roll *= 1.0 - 0.6 * reduction
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    revised = np.stack(
        [cp, sp * sr, sp * cr, np.zeros_like(t), cr, -sr, -sp, cp * sr, cp * cr], axis=1
    ).reshape(-1, 3, 3)

    # The clip interleaves motor and passive axes. Only motor positions and
    # their corresponding velocity goals change. Preserve most lateral sway.
    q = policy._content[:, :28:2].astype(np.float64)
    group = np.array([0.6, 0.6, 1.0, 1.0, 1.0, 0.55, 0.55, 0.55, 0.55, 0.6, 0.6, 1.0, 1.0, 1.0])
    anchor = 0.6 * centered(q, 48) + 0.4 * np.radians(policy.home_deg)
    goals = q + mix[:, None] * (centered(q, 13) - q)
    goals += reduction[:, None] * group * (anchor - goals)
    velocity = np.gradient(goals, 0.02, axis=0)
    if not all(np.isfinite(v).all() for v in (goals, velocity, revised)):
        raise ValueError("Nonfinite YMCA dance reference")
    rotation[active] = revised[active]
    policy._content[active, :28:2] = goals[active]
    policy._content[active, 28::2] = velocity[active]
    return body


def _mount_groove(policy):
    """Limit sudden leg and head target reversals after inference, before the usual joint clamps."""
    body = _soften_phrases(policy)
    original, clear = policy.infer, policy.reset_action_filter
    previous = last = None
    limit = np.radians(14.0)
    head_limit = np.radians(15.0)

    def reset():
        nonlocal previous, last
        previous = last = None
        clear()

    def infer(*args, **kwargs):
        nonlocal previous, last
        action = original(*args, **kwargs)
        now = policy.song_time
        i = policy.last_goal_frame
        weight = body[i] if i >= 0 and policy.active_specialist is None else 0.0
        if weight and last is not None and 0.0 < now - last < 0.080:
            delta = action - previous
            move = np.clip(delta * (1.0 - 0.065), -limit, limit)
            move[5:9] = np.clip(delta[5:9] * (1.0 - 0.1), -head_limit, head_limit)
            action = action + weight * (move - delta)
        previous, last = action, now
        return action

    policy.infer = infer
    policy.reset_action_filter = reset


def _mount_march_return(policy):
    """Settle the planted feet while the step actor hands control back to the main actor."""
    original, clear = policy.infer, policy.reset_action_filter
    release = ORIGINS[0] + 12 * PERIOD + 0.72
    # Joint order here is the actor's L leg, neck/head, R leg. Values are
    # relative to the model HOME. Preserve raw action history and final clamps.
    limits = np.radians(np.array([16.0] * 5 + [13.0] * 4 + [16.0] * 5))
    previous = last = None

    def reset():
        nonlocal previous, last
        previous = last = None
        clear()

    def infer(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs):
        nonlocal previous, last
        action = original(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs)
        now = policy.song_time
        # Final backward transfer only. Avoid acting on normal small
        # pitch changes, and never intervene after the step actor aborts.
        if policy.active_specialist == 1 and 128.10 < now < 129.70:
            excess = -float(grav[0]) * 57.295779513 - 12.0
            if excess > 0.0:
                fade = _smoothstep((now - 128.10) / 0.20) * _smoothstep((129.70 - now) / 0.22)
                ankle = math.radians(3.0) * fade * _smoothstep(excess / 5.0)
                action = action.copy()
                action[4] += ankle
                action[13] -= ankle
        u = now - release
        if not -0.6 <= u < 3.05:
            previous = last = None
            return action
        if u < 0.0:
            if policy.active_specialist != 0:  # missed or aborted march
                previous = last = None
                return action
        elif last is None or not 0.0 < now - last < 0.080:
            previous = last = None
            return action

        # The last planned step has landed before we start adding trim.
        # Positive pitch is forward. Use mirrored signs for the two legs.
        fade = _smoothstep((u + 0.32) / 0.20) * _smoothstep((0.58 - u) / 0.44)
        if fade:
            ankle = 4.0 * math.radians(fade)
            action = action.copy()
            action[4] += ankle
            action[13] -= ankle

        if u >= 0.0:
            # The main policy was producing large, fast reversals during
            # this transition, before the groove filter reached full weight.
            w = _smoothstep((3.05 - u) / 1.15)
            delta = action - previous
            move = np.clip(delta * (1.0 - 0.02), -limits, limits)
            action = action + w * (move - delta)
        previous, last = action, now
        return action

    policy.infer = infer
    policy.reset_action_filter = reset


def _chorus_weights(policy):
    """Use the three chorus ranges in timeline.json, with soft edges.
    Leave both specialist spans and their 900 ms reference previews intact.
    """
    t = np.arange(policy.n_frames, dtype=np.float64) / policy.fps

    def region(start, stop, edge):
        u = np.clip(np.minimum(t - start, stop - t) / edge, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    weight = sum(
        region(start - 0.45, end + 0.45, 0.90)
        for start, end in ((50.8636, 82.4921), (114.1206, 143.8886), (177.3776, 207.1456))
    )
    weight *= 1.0 - region(57.40, 68.40, 1.0)
    weight *= 1.0 - region(119.35, 133.55, 1.4)
    # During the first return, the step actor is finished but target previews
    # remain frozen. Allow the settling correction after the feet are planted.
    recovery = region(66.47, 68.85, 0.34)
    return weight, np.maximum(weight, recovery)


def _smooth_chorus_reference(policy, weight):
    """Filter the stored poses symmetrically at load time to avoid delaying beats."""
    taps = np.hanning(17)
    taps /= taps.sum()

    def smooth(values):
        values = values.astype(np.float64)
        target = np.convolve(values, taps, mode="same")
        return values + 0.72 * weight * (target - values)

    # Each motor is followed by a passive coordinate. Leave passive axes,
    # unmodified clips, yaw and mouth timing alone.
    axes = policy._content[:, :28:2]
    active = weight > 0.0
    goals = np.column_stack([smooth(axis) for axis in axes.T])
    velocity = np.gradient(goals, 1.0 / policy.fps, axis=0)
    rotation = policy._ref_tilt
    pitch = smooth(np.arctan2(-rotation[:, 2, 0], rotation[:, 0, 0]))
    roll = smooth(np.arctan2(-rotation[:, 1, 2], rotation[:, 1, 1]))
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    revised = np.stack(
        [cp, sp * sr, sp * cr, np.zeros_like(pitch), cr, -sr, -sp, cp * sr, cp * cr], axis=1
    ).reshape(-1, 3, 3)
    if not all(np.isfinite(v).all() for v in (goals, velocity, revised)):
        raise ValueError("Nonfinite YMCA chorus targets")
    rotation[active] = revised[active]
    axes[active] = goals[active]
    policy._content[active, 28::2] = velocity[active]


def _mount_chorus(policy):
    """Bound fast direction reversals and damp forward weight transfer."""
    ref, envelope = _chorus_weights(policy)
    _smooth_chorus_reference(policy, ref)
    # The recorded 56.4 s fall began several beats before March. Bring in
    # a small, mirrored ankle trim early, then release it before the step.
    t = np.arange(policy.n_frames, dtype=np.float64) / policy.fps
    v = np.clip(np.minimum(t - 52.4, 58.35 - t) / 1.05, 0.0, 1.0)
    trim = ref * (0.1 + (1.0 - 0.1) * v * v * (3.0 - 2.0 * v))
    # Actor order is left leg, four head/neck axes, right leg.
    limits = np.radians([8.5] * 5 + [7.0] * 4 + [8.5] * 5)
    original, clear = policy.infer, policy.reset_action_filter
    previous = last = None
    trend = 0.0

    def reset():
        nonlocal previous, last, trend
        previous = last = None
        trend = 0.0
        clear()

    def infer(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs):
        nonlocal previous, last, trend
        action = original(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs)
        now = policy.song_time
        i = policy.last_goal_frame
        weight = envelope[i] if i >= 0 and policy.active_specialist is None else 0.0
        if weight and last is not None and 0.0 < now - last < 0.080:
            # Positive x gravity means forward pitch. Use rate for a brief
            # prediction only. The actor and safety checks get unmodified IMU.
            pitch = math.degrees(float(grav[0]) + 0.04 * float(gyro_rad[1]))
            forward = _smoothstep((pitch - 4.0) / 6.0)
            # Allow a sustained backward lean to unload the ankle trim.
            trend += 0.165 * (math.degrees(float(grav[0])) - trend)
            online = _smoothstep((trend + 3.0) / 4.0)
            ankle = math.radians(2.6 * trim[i] * online + 1.4 * forward * weight)
            goal = action.copy()
            goal[4] += ankle
            goal[13] -= ankle
            delta = goal - previous
            move = np.clip(delta * 0.95, -limits, limits)
            scale = weight
            action = goal + scale * (move - delta)
        else:
            trend = 0.0
        previous, last = action.copy(), now
        return action

    policy.infer = infer
    policy.reset_action_filter = reset


def _mount_balance(policy, gain=0.55):
    """Short leg-only damping envelopes around observed forward surges."""
    t = np.arange(policy.n_frames) / policy.fps
    weight = np.zeros_like(t)
    # Song seconds. Leave the opening, March and both specialist handoffs alone.
    for start, stop, strength in (
        (54.1, 55.7, 0.45),
        (68.0, 69.8, 0.5),
        (77.5, 79.6, 0.8),
        (90.5, 92.5, 0.85),
        (119.0, 121.5, 0.9),
        (126.2, 127.65, 0.42),
        (131.4, 134.3, 1.0),
        (151.0, 153.2, 0.85),
        (158.7, 160.9, 0.9),
        (167.3, 169.2, 0.65),
        (220.2, 223.2, 1.0),
    ):
        x = np.clip(np.minimum(t - start, stop - t) / 0.55, 0.0, 1.0)
        weight += strength * x * x * (3.0 - 2.0 * x)
    original, clear = policy.infer, policy.reset_action_filter
    last = previous = owner = None

    def reset():
        nonlocal last, previous, owner
        last = previous = owner = None
        clear()

    def infer(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs):
        nonlocal last, previous, owner
        action = original(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs)
        now, current = policy.song_time, policy.active_specialist
        i = policy.last_goal_frame
        w = weight[i] * gain if i >= 0 else 0.0
        if w and last is not None and 0.0 < now - last < 0.080 and current == owner:
            # Smooth only abrupt leg motion, without feeding filtered values
            # into the actor history. Mirror ankle pitch in actor order.
            action = action.copy()
            for leg in (slice(0, 5), slice(9, 14)):
                delta = previous[leg] - action[leg]
                action[leg] += w * np.clip(0.22 * delta, -0.033, 0.033)
            lead = math.degrees(float(grav[0]) + 0.055 * float(gyro_rad[1]))
            brake = math.radians(1.9) * w * _smoothstep((lead - 4.0) / 6.0)
            action[4] += brake
            action[13] -= brake
        previous, last, owner = action.copy(), now, current
        return action

    policy.infer = infer
    policy.reset_action_filter = reset


def _mount_neck(policy):
    """Bound forward neck reach relative to the planned nod in the main dance."""
    home = np.radians(policy.home_deg[5:7]).astype(float)
    reference = policy._content[:, 10:14:2].astype(float)
    # The two servos have opposite pitch axes. Keep expressive yaw and roll
    # intact and limit only excess negative travel on each sagittal joint.
    lower = reference - np.radians([9.0, 13.0])
    lower[:, 0] = np.maximum(lower[:, 0], math.radians(-8.0))
    cap = math.radians(3.0)
    t = np.arange(policy.n_frames) / policy.fps

    def window(start, stop, edge):
        x = np.clip(np.minimum(t - start, stop - t) / edge, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    weights = (
        window(24.5, 225.0, 2.0)
        * (1.0 - window(57.8, 67.25, 0.86))
        * (1.0 - window(121.05, 130.67, 0.9))
    )
    original, clear = policy.infer, policy.reset_action_filter
    previous = last = None

    def reset():
        nonlocal previous, last
        previous = last = None
        clear()

    def infer(*args, **kwargs):
        nonlocal previous, last
        action = original(*args, **kwargs)
        i, now = policy.last_goal_frame, policy.song_time
        weight = weights[i] if i >= 0 and policy.active_specialist is None else 0.0
        if weight:
            action = action.copy()
            for j in (0, 1):
                raw = float(action[5 + j]) + home[j]
                target = max(raw, lower[i, j])
                if last is not None and 0.0 < now - last < 0.080:
                    target = max(previous[j] - cap, min(previous[j] + cap, target))
                action[5 + j] += weight * (target - raw)
        previous = (float(action[5]) + home[0], float(action[6]) + home[1])
        last = now
        return action

    policy.infer = infer
    policy.reset_action_filter = reset
