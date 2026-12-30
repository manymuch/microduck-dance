"""Opt-in hip trim in sustained rotation, outside the choreography of the step actors only."""

import math


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def limit(x, m):
    return min(m, max(-m, x))


class Grip:
    def __init__(self, v, h):
        self.v = v
        self.h = h
        self.reset()

    def reset(self):
        self.spin = self.bank = self.foot = self.load = self.ramp = 0.0
        self.last = None

    def apply(self, t, u, g, w, q, bias, ctrl):
        dt = 0.02 if self.last is None else min(0.06, max(0.0, t - self.last))
        self.last = t
        v = self.v
        env = smooth((u - 7.8) / 1.07) if u > 1.0 else smooth((-u - 2.96) / 1.05)
        env *= smooth((227.87 - t) / 1.04) * smooth(t / 0.83)
        # Estimate slow rotation around the inertial vertical. Leak prevents endless bias accumulation.
        omega = limit(
            (-float(g[1]) * float(w[1]) - float(g[2]) * (float(w[2]) - bias))
            / max(0.73, 1.0 - float(g[0]) ** 2),
            2.6,
        )
        self.spin = limit((1.0 - dt / v[7]) * self.spin + dt * omega, 1.08)
        slip = smooth((abs(self.spin) - v[1]) / 0.194)
        self.ramp += 0.046 * (slip - self.ramp)
        deviation = limit(self.spin, 0.46) * self.ramp
        sway = limit(-float(g[1]) * 9.0 + v[6] * float(w[0]), 1.0)
        self.foot += 0.27 * (limit(deviation * v[4] * sway, 0.078) - self.foot)
        safe = 1.0 - 0.89 * smooth((abs(g[0]) - 0.09) / 0.086)
        ql = math.degrees(ctrl[1] + self.h[1])
        qr = math.degrees(ctrl[10] + self.h[10])
        effort = 0.5 * (abs(ql - q[1]) + abs(qr - q[6]))
        self.load += 0.038 * (effort - self.load)
        comfort = 1.0 - smooth((self.load - v[2]) / 2.9)
        desired = limit(self.ramp * v[0] * comfort, 5.4)
        self.bank += 0.067 * (desired - self.bank)
        margin = max(0.0, 20.6 - max(abs(ql), abs(qr)))
        bank = env * math.radians(limit(self.bank * safe, margin))
        toe = (
            env
            * limit(self.foot + deviation * v[5] * limit((ctrl[1] + ctrl[10]) * 5.0, 1.0), 0.076)
            * safe
        )
        turn = env * limit((ctrl[0] + ctrl[9]) * v[3] * 0.5, 0.07) * self.ramp
        ctrl[0] += toe + turn
        ctrl[9] += turn - toe
        ctrl[1] += bank
        ctrl[10] -= bank
        return ctrl
