"""YMCA continuous Walk support, time-aligned gestures and two live step actors."""

import numpy as np
from .timing import START, PERIOD, ZERO
from .support import Support
from .expert import Expert
from .foot import Track


def smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def attach(song, walk, folder, cfg):
    perf = song.perf
    p = perf.pol
    original, clear, tick = p.infer, p.reset_action_filter, perf.tick
    ph = np.radians(p.home_deg)

    with np.load(folder / "motion/support.npz", allow_pickle=False) as info:
        if not (
            np.allclose(np.radians(walk.home_deg), info["walk"], atol=1e-6)
            and np.allclose(ph, info["song"], atol=1e-6)
            and info["cue"].shape == (11410, 35)
        ):
            raise ValueError("YMCA HOME or cue length mismatch")
        support = Support(info["cue"], cfg["shape"], np.radians(walk.home_deg))
        if "rescue" in cfg:
            from .reflex import Reflex

            support = Reflex(info["cue"], cfg["shape"], np.radians(walk.home_deg), cfg["rescue"])
    experts = [Expert(folder, section, p.meta) for section in ("march", "travel")]
    tracker = [None if v is None else Track(j, v) for j, v in enumerate(cfg["tracking"])]
    leads = [None, None]
    if cfg.get("lead"):
        from .pulse import Lead

        leads = [None if v is None else Lead(j, v, experts[j], ph) for j, v in enumerate(cfg["lead"])]
    from .cushion import Cushion

    pad = Cushion(cfg["cushion"], experts[1], ph)
    from .level import Level

    plane = [Level(x) for x in cfg["plane"]]
    from .brace import Brace

    brake = [None if val is None else Brace(j, val, experts[j]) for j, val in enumerate(cfg["brake"])]
    from .grip import Grip

    align = Grip(cfg["grip"], ph)
    from .anchor_guard import Anchor

    anchor = Anchor(cfg["anchor"], np.radians(walk.home_deg), ph)
    p.anchor = anchor

    def extra(j, i, grav, gyro_rad, angles, output):
        if tracker[j] is not None and p.step_owner == j and p.step_blocked is None:
            output = tracker[j].step(i, grav, gyro_rad, angles, output)
        if leads[j] is not None and p.step_owner == j and p.step_blocked is None:
            output = leads[j].update(i, grav, gyro_rad, output)
        if j == 1 and p.step_owner == j and p.step_blocked is None:
            output = pad.step(i, grav, gyro_rad, angles, output)
        if p.step_owner == j and p.step_blocked is None and brake[j] is not None:
            output = brake[j].apply(i, grav, gyro_rad, angles, output)
        return output

    partial = cfg["step_params"]
    p.step_experts = experts
    blend = 0.0
    p.step_owner = p.step_blocked = None

    def reset():
        nonlocal blend
        clear()
        support.reset()
        pad.clear()
        align.reset()
        anchor.reset()
        for b in brake:
            if b is not None:
                b.reset()
        for observer in plane:
            observer.reset()
        for e in experts + tracker + leads:
            if e is not None:
                e.reset()
        p.step_owner = p.step_blocked = None
        blend = 0.0

    def infer(grav, gyro_rad, angles_deg, vels_deg, *args, **kwargs):
        nonlocal blend
        t = p.song_time
        i = p.frame_index(t)
        sensors = grav, gyro_rad, angles_deg, vels_deg
        head = support.command(i, grav, gyro_rad, angles_deg)
        head = anchor.before(t, grav, gyro_rad, head)
        response = walk.infer(*sensors, ZERO, head, action_alphas=(0.35, 0.8))
        ctrl = support.apply(i, grav, gyro_rad, response) - ph
        p.gated = support.pressure
        j = int(t > 100)
        u = t - START[j]
        blend = 0.0
        p.step_owner = None
        p.last_goal_frame = i
        if -2.75 <= u < 12 * PERIOD + 1.85:
            plane[j].prepare(u, grav, gyro_rad, angles_deg)
            primary = original(*sensors, *args, **kwargs)
            blend = smooth((u + 2.0) / 1.35) * smooth((12 * PERIOD + 1.48 - u) / 1.22)
            p.step_owner = p.active_specialist
            if -1.43 < u < 12 * PERIOD + 0.7 and p.step_owner is None:
                p.step_blocked = j
            if partial[j] is not None and p.step_owner == j:
                primary = primary + experts[j].tune[i - experts[j].first]
                v = partial[j]
                beat = u / PERIOD
                boundary = smooth((beat + 0.8) / 0.8) * smooth((12.85 - beat) / 0.8)
                pitch = max(-0.16, min(0.16, grav[0] + 0.065 * gyro_rad[1])) * boundary
                roll = max(-0.23, min(0.23, grav[1] - 0.048 * gyro_rad[0])) * boundary
                primary[4] += v[22] * pitch
                primary[13] -= v[22] * pitch
                primary[2] += v[23] * pitch
                primary[11] -= v[23] * pitch
                primary[1] += v[24] * roll
                primary[10] += v[24] * roll
            if partial[j] is not None:
                blend *= 1.0 - partial[j][25] * smooth((u / PERIOD - 11.76) / 0.82)
            if p.step_blocked is None:
                beta, z = experts[j].act(i, plane[j].refine(u, grav), gyro_rad, angles_deg, vels_deg)
                if beta > 0.0:
                    leg_mix = cfg.get("imitate_leg", [1.0, 1.0])[j]
                    nominal = (1.0 - blend) * ctrl + blend * primary
                    return extra(
                        j,
                        i,
                        grav,
                        gyro_rad,
                        angles_deg,
                        (1.0 - beta * leg_mix) * nominal + beta * leg_mix * (z - ph),
                    )
            return extra(j, i, grav, gyro_rad, angles_deg, (1.0 - blend) * ctrl + blend * primary)
        return anchor.after(
            align.apply(t, u, grav, gyro_rad, angles_deg, p.gyro_bias_z, ctrl), response
        )

    def run(*args, **kw):
        if perf.mode == "walk":
            perf.mode = "dance"
        target, info = tick(*args, **kw)
        if blend == 0.0:
            perf.mode = info["mode"] = "walk"
            info["twist"] = ZERO
        return target, info

    p.infer, p.reset_action_filter = infer, reset
    perf.walk, perf.tick = walk, run
