"""Sole position from body attitude and ten leg encoders. No global position, compass or contact sensors."""

import numpy as np
from pathlib import Path
from functools import lru_cache
from math import sqrt, cos, sin, radians


@lru_cache(1)
def setup():
    with np.load(Path(__file__).resolve().parents[1] / "motion/feet.npz", allow_pickle=False) as a:
        return [(tuple(zip(a[f"p{k}"], a[f"r{k}"])), a[f"center{k}"], a[f"sole{k}"]) for k in [0, 1]]


def estimate(g, q):
    u = sqrt(max(0.35, 1.0 - g[0] * g[0]))
    axes = np.array([[u, -g[1] * g[0] / u, -g[2] * g[0] / u], [-g[0], -g[1], -g[2]]])
    soles = []
    for k, (arm, tip, mesh) in enumerate(setup()):
        T = axes
        px = py = 0.0
        for idx, (p, R) in enumerate(arm):
            x = T @ p
            px += x[0]
            py += x[1]
            a = radians(q[5 * k + idx])
            c = cos(a)
            s = sin(a)
            T = T @ R
            T = T @ np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
        soles.append((px + T[0] @ tip, py + np.min(mesh @ T[1])))
    return soles[0][0] - soles[1][0], soles[0][1] - soles[1][1]


from .timing import START, PERIOD
import math


def smooth(x):
    u = max(0.0, min(1.0, x))
    return u * u * (3.0 - 2.0 * u)


def pulse(t, mean, width):
    return math.cos(1.5707963267948966 * max(-1.0, min(1.0, (t - mean) / width))) ** 2


class Track:
    def __init__(self, j, v):
        self.k = j
        self.v = np.asarray(v)
        self.reset()

    def reset(self):
        self.n = -1
        self.x = None
        self.last = None
        self.last_dx = 0.0
        self.xp = self.yp = 0.0
        self.high = 0.0
        self.act = np.zeros(14, "f")
        self.seq = np.zeros(2, "f")

    def step(self, i, g, w, angles, ctrl):
        beat = (i * 0.02 - START[self.k]) / PERIOD
        if not -0.39 <= beat < 12.46:
            return ctrl
        v = self.v
        j = max(0, min(11, int(beat)))
        u = beat - j
        a = 9 * (j % 2)
        b = 9 - a
        d = 1 if j % 2 == 0 else -1
        direction = 1 if j < 6 else -1
        x, y = estimate(g, angles)
        if self.x is None:
            self.x = x
        if self.n != j:
            self.n = j
            self.last = x
            self.high = 0.0
        # Use the incoming, mostly double-support part of each beat as the origin.
        if u < 0.26:
            self.last += 0.38 * (x - self.last)
        if u < 0.012:
            self.high = 0.0
        self.high = max(self.high, y * d)
        swing = 0.0 if self.k == 0 else direction * (14.0 if j in (0, 5, 6, 11) else 22.0)
        along = d * (x - self.last)
        ideal = swing * smooth((u - 0.44) / 0.57)
        ahead = 0.5 * (x - self.x)
        if self.k:
            # The measured relative motion masks any global translation during the pivot.
            window = pulse(u, 0.61, 0.415)
            discrepancy = max(-17.0, min(17.0, ideal - along))
            swing_res = (v[0] if j < 6 else v[1]) * discrepancy
            overshoot = (
                -(x - (1.0 if j < 6 else -1.0) * d * 8.0 * (2.0 * smooth((u - 0.44) / 0.56) - 1.0)) * d
            )
            swing_res += v[2] * max(-13.0, min(13.0, overshoot))
            plan = (
                (v[15] if j < 6 else -v[16])
                - v[17] * (j == 6)
                - v[18] * (j == 7)
                - v[19] * (j == 11)
                + v[20] * (j == 0)
            )
            X = (plan + swing_res) * window
        else:
            X = (v[15] + v[18] * d - v[0] * along - v[1] * d * ahead) * pulse(u, 0.65, 0.45)
        # Raw sole difference is in mm. Support compliance absorbs part of that height.
        given = max(-5.0, min(12.0, (21.0 * pulse(u, 0.695, 0.355) - d * y)))
        lift = (
            v[21]
            + v[22] * (j < 5)
            + v[23] * (j == 1)
            + v[24] * (j in (6, 7))
            + v[25] * (j == 11)
            + v[26] * d
        )
        lift = (lift + v[3] * given + v[4] * (19.0 - self.high)) * pulse(u, v[9], v[13])
        lift += v[27] * pulse(u, 0.60, 0.20)
        lift = max(-4.0, min(8.2, lift))
        rel = v[8]
        swing_h = rel * lift
        support_h = (rel - 1.0) * lift
        X = max(-6.0, min(6.0, X))
        # Couple plantar orientation and shift so both heels still land.
        f = v[11] * X
        Xh = X - f
        command = [0.0] * 14
        command[a + 2] = d * (1.2 * swing_h - 0.71 * Xh)
        command[a + 3] = d * (1.68 * swing_h + v[6] * Xh)
        command[a + 4] = d * (0.48 * swing_h + (0.71 + v[6]) * Xh + v[28] * pulse(u, 0.57, 0.42))
        command[b + 2] = -d * (1.15 * support_h + 0.81 * f)
        command[b + 3] = -d * (1.94 * support_h - v[7] * f)
        command[b + 4] = -d * (0.79 * support_h - (0.81 + v[7]) * f)
        on = smooth((beat + 0.38) / 1.0) * smooth((12.36 - beat) / 0.64)
        p = math.degrees(g[0] + 0.094 * w[1])
        r = math.degrees(g[1] - 0.068 * w[0])
        soft = pulse(u, v[10], v[14])
        primary = v[29] + v[30] * (j >= 6) + v[31] * (j >= 9)
        hip = on * (primary + p * v[32] + v[36] * math.sin(beat * math.pi))
        ankle = on * (-primary + p * v[33] + v[37] * (j >= 6))
        bank = on * ((v[34] + v[35] * (j >= 6)) * r + v[38] * math.sin(math.pi * beat))
        command[1] = bank
        command[10] = bank
        command[2] += hip
        command[11] -= hip
        command[4] += ankle
        command[13] -= ankle
        command[5] = on * (p * v[39] + v[5] * r)
        command[a + 1] += v[12] * soft * p * d
        for k in (1, 2, 3, 4, 5, 10, 11, 12, 13):
            self.act[k] += 0.58 * (math.radians(max(-10.0, min(10.0, command[k]))) - self.act[k])
        return ctrl + self.act
