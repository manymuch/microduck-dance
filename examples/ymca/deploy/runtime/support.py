"""Feedback during continuous Walk. All computations in radians."""

import numpy as np


def bound(x, lo, hi):
    return max(lo, min(hi, x))


def ease(x, clip):
    x = clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def signal(c, x, gx, gy, wx, wy, pitch, trim0, old, act, state, stack, clip=bound):
    # Sensor pitch residual relative to the requested motion. Filter before deciding to attenuate gestures.
    trim = clip(trim0 + 0.02 * (0.66 * (c[4] - pitch) - 0.52 * trim0), -0.31, 0.31) * c[26]
    dx = gx - c[24] * x[22]
    dw = wy - c[25] * x[22]
    forward = dx + x[19] * dw
    y = old + x[21] * (forward - old)
    urgent = ease((abs(y) - x[18]) / x[20], clip) * ease((abs(gx) - 0.029) / 0.068, clip)
    fast = ease((abs(gx) - 0.126) / 0.083, clip)
    side = ease((abs(gy - 0.091 * wx) - 0.151) / 0.112, clip)
    safety = 1.0 - (1.0 - urgent) * (1.0 - fast) * (1.0 - 0.74 * side)
    decay = act * x[23]
    risk = decay + clip(safety - decay, 0.0, 1.0)
    damp = state + x[24] * (risk - state)
    d = damp * c[27]
    # Balance is internal to Walk. Its support response is never scaled by the gesture gain.
    head = stack(
        [
            c[0],
            clip(x[0] * c[1] + trim, -1.0, 1.0) * (1.0 - d * x[25]),
            c[2] * x[1] * (1.0 - d * x[25] * 0.60),
            c[3] * x[2] * (1.0 - d * x[25] * 0.68),
        ]
    )
    return head, trim, y, risk, damp


def overlay(c, x, u, anchor, q, gx, gy, wx, wy, wz, sense, damp, stack, clip=bound):
    # u is current Walk in physical joint angles. q is the same vector softened relative to initial stance.
    # A fall prediction eases only the decorative component. The unmodified Walk support is always active.
    onset, gate = c[27], c[28]
    alarm = clip((abs(gy - 0.122 * wx) - 0.104) * 5.0 + (abs(gx) - 0.054) * 3.5, 0.0, 1.0)
    rest = clip(1.0 - x[13] * damp - 0.22 * alarm, 0.14, 1.0)
    value = rest * onset + (1.0 - onset) * (1.0 - 0.34 * alarm)
    d = damp * onset
    limb = clip(sense, -0.24, 0.24)
    p = clip(gx - c[24] * x[22], -0.2, 0.2)
    w = clip(0.112 * (wy - c[25] * x[22]), -0.2, 0.2)
    r = clip(gy - 0.098 * wx, -0.22, 0.22)
    # Respect the learned relative geometry of the two feet. Bilateral offsets are mirrored in sagittal axes.
    k = value * c[30]
    rock = c[29] * value
    face = c[5]
    fast = c[32] * 0.064
    nod = c[33] * 0.010
    sway = c[34] * 0.054
    trim = x[16] * c[26]
    control = clip(x[15] + d * (1.0 - x[15]), 0.0, 1.0)
    a, b = gate * fast, gate * nod
    pitch = clip(
        (
            x[26] * p
            + x[27] * w
            + x[28] * d * limb
            + x[34] * k
            + x[36] * a
            + x[37] * b
            + x[40] * abs(rock)
        )
        * onset,
        -0.131,
        0.131,
    )
    ankle = (
        clip(
            (
                x[29] * p
                + x[30] * w
                + x[31] * d * limb
                + x[35] * k
                + x[38] * a
                + x[39] * b
                + x[41] * abs(rock)
            )
            * onset,
            -0.13,
            0.13,
        )
        + trim
    )
    flex = clip((x[32] * abs(p) + x[33] * d * abs(limb) + x[42] * w + x[43] * p) * onset, -0.085, 0.085)
    side = clip((x[44] * r + x[45] * wx * 0.084 + x[46] * sway) * onset, -0.089, 0.089)
    yaw = clip((x[47] * r + x[48] * sway + x[49] * rock) * gate, -0.085, 0.085)
    neck = clip((x[50] * p + x[51] * w + x[52] * limb * d + x[53] * k) * onset, -0.11, 0.11)
    h = x[6] * value
    knee = x[7] * value
    hip = x[8] * value
    foot = x[9] * value
    rot = x[10] * value

    def leg(k, sign):
        return [
            rot * c[10 + k] + sign * yaw,
            h * c[11 + k] + side,
            hip * c[12 + k] + sign * (pitch + 0.61 * flex),
            knee * c[13 + k] + sign * flex,
            foot * c[14 + k] + sign * (ankle + 0.39 * flex),
        ]

    z = gx * 0.0
    delta = stack(leg(0, 1.0) + [z, z, z, z] + leg(9, -1.0))
    head0 = u[5] + value * c[6] * x[11]
    top = head0 + c[26] * (clip(head0, 0.19, 0.57) - head0) - neck
    target = top + face * x[3]
    err = u[6] + x[11] * c[7] * value - target
    nod = target + clip(err, -0.105, 0.105)
    head = stack([top, nod, u[7] + x[4] * value * c[8], u[8] + x[5] * value * c[9]])
    return delta, head, control


class Support:
    def __init__(self, cues, params, home):
        self.ref = cues
        self.x = [float(v) for v in params]
        self.home = home
        self.span = np.array([0.075] * 5 + [0.087, 0.087, 0.095, 0.095] + [0.075] * 5, "f")
        self.reset()

    def reset(self):
        self.trim = self.lead = self.engaged = self.pressure = 0.0
        self.filt = self.anchor = self.prev = None

    def command(self, i, g, w, q):
        head, self.trim, self.lead, self.engaged, self.pressure = signal(
            self.ref[i].tolist(),
            self.x,
            g[0],
            g[1],
            w[0],
            w[1],
            np.deg2rad(q[11] - q[10]),
            self.trim,
            self.lead,
            self.engaged,
            self.pressure,
            list,
        )
        return head

    def apply(self, i, g, w, a):
        x = self.x
        c = self.ref[i].tolist()
        u = self.home + a
        if self.anchor is None:
            self.anchor = u.copy()
        drift = u - self.anchor
        extra = drift - 0.19 * np.tanh(drift / 0.19)
        q = u - extra * (x[12] * (1.0 - self.pressure))
        delta, head, control = overlay(
            c, x, u, self.anchor, q, g[0], g[1], w[0], w[1], w[2], self.lead, self.pressure, np.asarray
        )
        goal = q + delta
        goal[5:9] = head
        alpha = 0.56 + (x[14] - 0.56) * max(
            c[27], bound((max(abs(w[0]), abs(w[1]), 0.35 * abs(w[2])) - 0.25) / 0.45, 0.0, 1.0)
        )
        if self.filt is None:
            self.filt = goal.copy()
        self.filt += alpha * (goal - self.filt)
        leg = self.filt + control * (u - q)
        leg[5:9] = head
        if self.prev is not None:
            ratio = bound((self.pressure - 0.10) * 1.4, 0.0, 1.0)
            leg = self.prev + np.clip(
                leg - self.prev, -self.span * (1.0 + ratio), self.span * (1.0 + ratio)
            )
        self.prev = leg.copy()
        return leg
