import hashlib
import json
import math
from pathlib import Path

import numpy as np
from . import song_dance

from .rl_core import MOTOR_IDS

ALL_MASK = 0x7FFF

BASE = Path(__file__).resolve().parents[1]
VERSION = "ymca"
MANIFEST = "manifest.json"
PIN = "f86e28d03e436f7a9e365dddf0f9772b8070ac33bd0fbc09da1fd96ffa07f499"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base():
    manpath = BASE / MANIFEST
    if digest(manpath) != PIN:
        raise ValueError("YMCA manifest integrity error")
    m = json.loads(manpath.read_text())
    if m["song_version"] != VERSION or not m["clamp_required"]:
        raise ValueError("YMCA version or clamp setting mismatch")
    for name, wanted in m["sha256"].items():
        f = (BASE / name).resolve()
        if not (f.is_relative_to(BASE) or f == BASE.parent / "timeline.json") or digest(f) != wanted:
            raise ValueError("YMCA asset mismatch for " + name)
    from .duet import mount

    cfg = json.loads((BASE / m["config"]).read_text())
    if (
        cfg["kind"] != "duet"
        or cfg["gap"] != 0.18
        or cfg["limit"] != 21
        or cfg["early"] != 0.06
        or len(cfg["params"]) != 2
        or not 0.50 <= cfg["retreat"] <= 1.13
    ):
        raise ValueError("YMCA specialist guards mismatch")
    for j, row in enumerate(cfg["params"]):
        if (
            len(row) not in ((29, 53) if j == 0 else (59, 83))
            or not all(map(math.isfinite, row))
            or list(row[6:8]) != [1.45, 0.72]
            or min(row[3], row[5]) <= 0.1
        ):
            raise ValueError("YMCA step trajectory mismatch")
    performer, message = song_dance.load_song_performer(
        BASE / m["model"],
        BASE / m["motion"],
        BASE / m["script"],
        None,
        alpha=m["head_alpha"],
        check_hash=True,
    )
    if performer is None:
        raise RuntimeError(message)
    perf = performer.perf
    policy = perf.pol
    if (
        policy.meta["motion_sha256"] != m["sha256"][m["motion"]]
        or len(policy.home_deg) != 14
        or not np.isfinite(policy.home_deg).all()
        or policy.clamp_lo is None
        or policy.clamp_hi is None
        or perf.script.segments
        or len(perf.script.mouth_events) != 74
        or policy.n_frames != 11410
        or abs(performer.duration_s - 228.18) > 0.001
    ):
        raise ValueError("YMCA trajectory, HOME or script mismatch")
    performer.set_action_alphas(leg=m["leg_alpha"], head=m["head_alpha"])
    mount(policy, BASE / m["step_model"], cfg)
    if "bias_limit" in m:
        from .bias import bind

        bind(policy, m["bias_limit"])
    from .control import mount as mount_control

    mount_control(policy)
    zero = np.zeros((1, 668), np.float32)
    vals = policy.step_session.run(None, {"obs": zero})[0]
    if vals.shape != (1, 14) or not np.isfinite(vals).all():
        raise ValueError("YMCA invalid specialist output")
    performer.version, performer.manifest = VERSION, m
    performer.attach_step = lambda worker, session: attach_step(
        worker, session, policy, BASE / m["step_model"]
    )
    performer.guard = guard
    performer.duet_last_sent = None
    return performer, VERSION + " | " + message


def attach_step(worker, session, policy, model):
    """Use the same Rust actor channel as the main 668-input model."""
    before = policy.step_session
    index = worker.load(model, 668, policy.home_deg)
    for probe in (np.zeros((1, 668), np.float32), np.linspace(-0.1, 0.1, 668, dtype=np.float32)[None]):
        a = before.run(None, {"obs": probe})[0].ravel()
        b = worker.infer(index, probe)
        if not np.isfinite(a).all() or not np.isfinite(b).all() or np.max(np.abs(a - b)) >= 1.0e-5:
            raise ValueError("YMCA Rust and ONNX Runtime step predictions differ")
    policy.step_session = session(worker, index, before)


def guard(c, now, starting=False):
    """Apply clip abort conditions to this candidate. No ownership or torque changes here."""
    fb, state = c.feedback, c.filtered
    if not math.isfinite(now) or fb is None or not state or c.mode not in ("policy", "shadow"):
        return "YMCA requires fresh Walk feedback."
    if c.mode == "policy" and (not fb.enabled or c.arm_pending or fb.command_held):
        return "YMCA requires stable powered Walk."
    if fb.servo_errors is None or len(fb.servo_errors) != len(MOTOR_IDS):
        return "YMCA stopped for missing servo diagnostics."
    # Share the feedback thread's per-servo episode counts. A third pulse can
    # already have cleared by the next 50 Hz policy tick.
    alarms = c._encoder_alarms
    if alarms or any(fb.servo_errors):
        since = None if starting else c.dance_started_at
        faults = []
        for index, code in enumerate(fb.servo_errors):
            tracker = alarms.get(index)
            if code and not (
                code == 0x02
                and tracker is not None
                and tracker.started is not None
                and tracker.level == "brief"
            ):
                faults.append(f"ID {MOTOR_IDS[index]} code 0x{code:02X}")
            elif (
                tracker is not None
                and tracker.level in ("persistent", "repeated")
                and since is not None
                and tracker.last >= since
            ):
                faults.append(f"ID {MOTOR_IDS[index]} code 0x02 ({tracker.level})")
        if faults:
            return "YMCA stopped for servo alarm on " + ", ".join(faults) + "."
    if (
        c.battery_phase != "normal"
        or c.bridge_recovery
        or c.fault_hold
        or c.roller_mode
        or fb.calibrating
        or fb.servo_debugging
        or not fb.imu_ok
        or fb.mask != ALL_MASK
        or fb.flags & 4
        or not state.get("imu_fusion_ready")
    ):
        return "YMCA stopped for battery, servo, mode or IMU status."
    if not 0 <= now - c.rx_time + ((fb.sample_us - fb.imu_us) & 0xFFFFFFFF) / 1e6 <= 0.080 or (
        c.mode == "policy" and fb.command_age_us >= 100000
    ):
        return "YMCA stopped for stale MCU feedback."
    # Use the shared Walk low-voltage timer. Invalid telemetry still stops the dance.
    rail = c._battery_voltage(now)
    if rail is None or not math.isfinite(rail) or rail <= 0 or now < c.diagnostic_time:
        return "YMCA requires a fresh, valid battery voltage reading."
    g = state["grav"]
    if not all(map(math.isfinite, (*g, *state["gyro_rad"]))) or math.hypot(*g) < 0.5:
        return "YMCA stopped for invalid IMU data."
    if math.atan2(math.hypot(*g[:2]), -g[2]) >= math.radians(30.0):
        return "YMCA stopped at 30 degrees of body tilt."
    if starting:
        if (
            c._walk_entry
            or c._hold_entry
            or c._roulade_recovery_guard
            or c.policy is not c.walk_policy
            or c.stall.phase != "idle"
            or c.recovery.phase != "walk"
            or any(c.twist)
        ):
            return "YMCA requires ordinary stationary Walk."
    else:
        last = c.song_policy.duet_last_sent
        if last is not None and now - last > 0.080:
            return "YMCA command gap exceeded 80 ms."
    return ""


def load():
    """Return a new performer and its continuously running balance policy."""
    from .policy import Policy
    from .motion import attach

    song, _ = _base()
    walk = Policy()
    ok, reason = walk.load(BASE / "models/walk.onnx")
    if not ok or walk.obs_history != 15 or not np.isfinite(walk.home_deg).all():
        raise ValueError(f"Incompatible walk model: {reason}")
    walk.action_scale = 1.0
    walk.set_action_alphas(leg=0.35, head=0.80)
    attach(song, walk, BASE, json.loads((BASE / "motion/balance.json").read_text()))
    return song, walk
