"""Measure the disagreement of foot-plane pitch and IMU before stepping.
Only the learned residual is allowed to use an adjusted input. Safety, Walk,
primary action, slip response, reflexes and operator feedback see the original IMU.
"""

import math


def bound(x, hi):
    return min(hi, max(-hi, x))


def ramp(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


class Level:
    def __init__(self, settings):
        self.v = tuple(settings)
        self.reset()

    def reset(self):
        self.sum_pitch = self.sum_roll = self.weight = 0.0
        self.ref_pitch = self.ref_roll = 0.0

    def prepare(self, seconds, g, w, q):
        # Only trust the short double-support interval before transferring ownership.
        if not -2.74 < seconds < -1.77:
            return
        if abs(w[0]) > 0.59 or abs(w[1]) > 0.63 or abs(g[0]) > 0.141 or abs(g[1]) > 0.15:
            return
        # Incoming q in degrees, legs 10..14 followed by 20..24.
        left = math.radians(-q[2] + q[3] - q[4])
        right = math.radians(q[7] - q[8] + q[9])
        if abs(left - right) > 0.120:
            return
        roll = 0.5 * math.radians(q[1] + q[6])
        floor = 0.5 * (left + right)
        z = 1.0 / (1.0 + (w[0] * 2.0) ** 2 + (w[1] * 2.0) ** 2 + ((left - right) * 14.0) ** 2)
        self.sum_pitch += z * bound(float(g[0]) - floor, 0.098)
        self.sum_roll += z * bound(float(g[1]) - roll, 0.065)
        self.ref_pitch += z * float(g[0])
        self.ref_roll += z * float(g[1])
        self.weight += z

    def refine(self, u, g):
        if self.weight < 6.0 or u < -1.76:
            return g
        v = self.v
        p = (v[0] * self.sum_pitch + v[1] * self.ref_pitch) / self.weight
        r = (v[2] * self.sum_roll + v[3] * self.ref_roll) / self.weight
        # Prior decays by the exit with the unchanged specialist weight.
        strength = ramp((self.weight - 6.0) / 11.0) * ramp((u + 1.76) / 1.0)
        x = bound(-p, 0.055) * strength
        y = bound(-r, 0.023) * strength
        if not x and not y:
            return g
        # First-order tilt rotation, with normalization. Never persist after reset.
        a = float(g[0]) - x * float(g[2])
        b = float(g[1]) - y * float(g[2])
        c = float(g[2]) + x * float(g[0]) + y * float(g[1])
        d = math.sqrt(a * a + b * b + c * c)
        return [a / d, b / d, c / d]
