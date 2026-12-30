import numpy as np


# Clock-driven corrections for a single specialist window. Radians in policy order.
def _base(b, tr, p, retreat=1.0):
    (
        lift,
        stride,
        off,
        width,
        mid,
        wide,
        phase,
        post,
        turn,
        swing,
        feed,
        hr,
        ar,
        feedback,
        dl,
        db,
        initR,
        lastL,
        lastR,
        dplus,
        dminus,
        knee,
        ank,
        roll,
        base,
        pitch,
        early,
        late,
        over,
    ) = p[:29]
    out = np.zeros((len(b), 14))

    def ramp(x):
        x = x.clip(0, 1)
        return x * x * (3 - 2 * x)

    on = ramp((b + 0.48) * 2) * ramp((12.24 - b) * 2)
    for foot in range(2):
        k = foot * 9
        s = 1 - 2 * foot
        j = (np.rint((b - off - foot) / 2) * 2 + foot).clip(foot, 10 + foot)
        a = b - j
        curve = np.cos(np.pi * np.minimum(0.5, np.abs(a - off) / width)) ** 2
        f = (
            lift + s * dl + db * (j >= 6) + initR * (j == 1) + lastL * (j == 10) + lastR * (j == 11)
        ) * curve
        dx = np.zeros_like(f)
        sign = np.where(j < 6, 1, -1)
        if tr:
            u = ramp((a - mid) / wide + 0.5)
            before = np.where((j == 0) | (j == 6), 0, -1)
            after = np.where((j == 5) | (j == 11), 0, 1)
            dx = (before + (after - before) * u) * sign * (stride + sign * dplus + s * dminus)
            dx *= ramp((b + 0.15) * 4) * ramp((12.15 - b) * 4)
            dx += swing * sign * np.sin(2 * np.pi * np.clip((a - mid) / wide, -0.5, 0.5))
            dx += sign * ((j == 0) + (j == 6)) * early * ramp((a - 0.28) * 2.4) * ramp((1.40 - a) * 2.4)
            dx += sign * ((j == 5) + (j == 11)) * late * ramp((a - 0.28) * 2.4) * ramp((1.40 - a) * 2.4)
            if len(p) > 29:
                # Smooth transfer of both legs around the stance centre, no jumps between swings.
                support, sw, offset, angle, dk, bias = p[29:35]
                gap = np.zeros_like(b)
                lean = np.zeros_like(b)
                for step in range(12):
                    fwd = 1 if step < 6 else -1
                    who = 1 if step % 2 == 0 else -1
                    sub = b - step
                    d = 2 if step % 6 not in (0, 5) else 1
                    lead = mid if who == s else offset
                    widthx = wide if who == s else sw
                    gap += d * fwd * who * ramp((sub - lead) / widthx + 0.5)
                    lean += fwd * angle * np.sin(np.pi * ramp((sub - 0.42) / 0.95 + 0.5)) ** 2
                sign2 = 1 - 2 * ramp((b - 5.48) / 0.9)
                g = s * gap * (stride + sign2 * dplus + s * dminus) + lean
                g += swing * sign * np.sin(2 * np.pi * np.clip((a - mid) / wide, -0.5, 0.5))
                g += (
                    sign
                    * ((j == 0) | (j == 6))
                    * early
                    * ramp((a - 0.28) * 2.4)
                    * ramp((1.40 - a) * 2.4)
                )
                g += (
                    sign
                    * ((j == 5) | (j == 11))
                    * late
                    * ramp((a - 0.28) * 2.4)
                    * ramp((1.40 - a) * 2.4)
                )
                dx = dx + (g - dx) * support
                f += dk * curve * sign
                dx += on * sign2 * bias
            if len(p) >= 47:
                # Individual landing target offset, smoothly washed out while this leg bears weight.
                offset = p[35:47][j.astype(int)] * sign
                dx += offset * ramp((a - 0.30) / 0.36) * ramp((1.45 - a) / 0.72)
                if len(p) >= 59:
                    f += p[47:59][j.astype(int)] * curve
        if tr:
            dx *= 1.0 - (1.0 - retreat) * ramp((b - 7.25) / 1.3)
        leg = on * (base + pitch * sign * tr)
        out[:, k + 2 : k + 5] = (
            s
            * np.array(
                [
                    hr * f - (1 - knee * 0.36) * dx - leg,
                    f + knee * dx,
                    ar * f + (1 + knee * 0.64) * dx + leg + on * ank,
                ]
            ).T
        )
        out[:, k + 1] = turn * s * curve + on * (roll * np.sin((b + 0.18) * np.pi) + over * s)
    return np.radians(out)


def plan(b, tr, p, retreat=1.0):
    """Build static actuator corrections on the original absolute-time lattice.

    Optional 24-parameter basis. We evaluate it only at initialization. The
    specialist receives the same 668 inputs, feedback, and action history.
    At most 5 degrees of extra offset per joint, before normal joint clamps.
    """
    base = 59 if tr else 29
    if len(p) <= base:
        return _base(b, tr, p, retreat)
    if len(p) != base + 24 or not np.isfinite(p).all():
        raise ValueError("Invalid phase correction vector")
    out = _base(b, tr, p[:base], retreat)
    q = p[base:]
    corr = np.zeros_like(out)

    def ramp(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def bump(x, center, width):
        return np.cos(np.pi * np.clip((x - center) / width, -0.5, 0.5)) ** 2

    on = ramp((b + 0.34) / 0.6) * ramp((12.3 - b) / 0.6)
    # Correct direction as each foot bears weight, never rotate the sound clock.
    phase_a = np.sin(np.pi * b)
    phase_b = np.cos(np.pi * b)
    lead = ramp((b + 0.25) / 0.42) * ramp((1.62 - b) / 0.75)
    tail = ramp((b - 10.2) / 0.85) * ramp((12.22 - b) / 0.36)
    direction = (1.0 - 2.0 * ramp((b - 5.38) / 1.1)) if tr else 1.0
    for foot in range(2):
        k = 9 * foot
        s = 1.0 - 2.0 * foot
        j = np.clip(2 * np.rint((b - 0.49 - foot) * 0.5) + foot, foot, 10 + foot)
        t = b - j
        # Level the toe through impact. Positive pulse varies lift shaping.
        up = bump(t, 0.255, 0.56)
        mid = bump(t, 0.475, 0.61)
        down = bump(t, 0.735, 0.54)
        plant = bump(t, 0.955, 0.52)
        footload = bump(t, -0.24, 0.68) + bump(t, 1.76, 0.68)
        corr[:, k] = s * (q[0] + q[1] * phase_a + q[2] * phase_b) + q[3] * mid + q[4] * lead * s * tr
        corr[:, k + 1] = q[5] * phase_b + q[6] + q[7] * lead * phase_a + q[8] * tail * phase_a
        height = (
            q[9] * up
            + q[10] * down
            + q[11] * plant
            + q[12] * footload
            + q[13] * s * down
            + q[14] * lead * (up + mid)
            + q[15] * tail * down
        )
        shift = direction * (q[16] * up + q[17] * down + q[18] * plant + q[19] * footload)
        if not tr:
            # Bias only the first pair towards center while the entry rocks.
            shift += q[4] * ramp((t - 0.27) / 0.42) * ramp((1.47 - t) / 0.74) * (j < 2)
        err = q[20] * up + q[21] * down + q[22] * plant + q[23] * footload
        corr[:, k + 2] = s * (0.70 * height - shift)
        corr[:, k + 3] = s * height
        corr[:, k + 4] = s * (0.29 * height + shift + err)
    return out + np.radians(on[:, None] * np.clip(corr, -5.0, 5.0))
