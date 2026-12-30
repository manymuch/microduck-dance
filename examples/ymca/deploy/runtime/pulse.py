"""12-beat control layer. Reference-residual filtering to keep the beat precise.

An absolute target low-pass delays touchdown. Filter deviation from the gesture
instead, and use a phase-dependent sagittal correction spanning both supporting
legs. The numerical fit sees actuators and variations, the runtime sees only
IMU and the ordinary gesture outputs. No future live readings are needed.
"""

from .timing import START, PERIOD
from math import sin, pi


def limit(x, a):
    return max(-a, min(x, a))


def ramp(x):
    x = max(0.0, min(x, 1.0))
    return x * x * (3.0 - 2.0 * x)


class Lead:
    def __init__(self, j, settings, expert, home):
        self.v = tuple(map(float, settings))
        self.begin = START[j]
        self.end = self.begin + 12 * PERIOD
        self.off = expert.first
        self.ref = expert.ref
        self.home = home
        self.tail = expert.ref[:, 34:] + expert.offset - home
        self.reset()

    def reset(self):
        self.pi = 0.0
        self.old = None
        self.rate = 0.0
        self.residual = None

    def update(self, i, g, w, out):
        t = i * 0.02
        if t < self.begin - 1.0 or t > self.end + 1.18:
            return out
        k = i - self.off
        v = self.v
        r = self.ref[k]
        # Time to return to two-foot support in seconds. b=12 is final contact.
        u = t - self.end
        b = (t - self.begin) / PERIOD
        gate = ramp((b + 1.85) / 1.36) * ramp((1.02 - u) / 0.66)
        tail = ramp((u + 0.99) / 0.70)
        settle = ramp((u + 0.214) / 0.31)
        reverse = ramp((b - 4.83) / 1.38)
        sn = sin(pi * b)
        # Track the reference-relative error instead of damping useful rhythm.
        measured = float(g[0]) - v[0] * float(r[0])
        omega = float(w[1]) - v[1] * float(r[4])
        bank = limit(float(g[1] - r[1]) - 0.089 * float(w[0] - r[3]), 0.16)
        self.rate += v[2] * (omega - self.rate)
        prediction = measured + v[3] * self.rate
        self.pi += v[4] * (prediction - self.pi)
        lead = limit(self.pi, 0.245)
        vel = limit(self.rate * 0.093, 0.20)
        err = limit(measured, 0.17)
        danger = ramp((abs(self.pi) - v[5]) / 0.127)
        turn = reverse * v[6] + v[7] * tail
        # Limit changes in residuals relative to the phase path to avoid
        # introducing lag on large intentional knee and ankle movements.
        path = self.tail[k]
        dev = out - path
        if self.old is None:
            self.old = dev.copy()
        if self.residual is None:
            self.residual = dev.copy()
        removal = v[8] + turn + v[9] * danger
        removal = max(-0.12, min(0.65, removal))
        self.residual += v[10] * (dev - self.residual)
        d = path + (1.0 - removal) * self.residual
        y = out + gate * (d - out)
        # The sagittal regulator anticipates the final step. Stance-leg
        # reaction and swing-foot placement are distinct control outputs.
        grip = 1.0 - v[11] * settle
        hip = v[12] * lead + v[13] * err + v[14] * vel
        foot = v[15] * lead + v[16] * err + v[17] * vel
        drop = v[18] * abs(lead) + v[19] * vel
        hip += (v[20] * lead + v[21] * vel) * tail
        foot += (v[22] * lead + v[23] * vel) * tail
        hip += reverse * v[24] + tail * v[25] + settle * v[26]
        foot += reverse * v[27] + tail * v[28] + settle * v[29]
        scale = gate * grip
        bend = limit(scale * drop, 0.070)
        hip = limit(scale * hip + 0.64 * bend, 0.145)
        ankle = limit(scale * foot + 0.36 * bend, 0.145)
        move = limit(
            (lead * v[30] + vel * v[31] + v[32] * bank * sn) * 0.52 * gate * sn * (1.0 - settle), 0.061
        )
        y[2] += hip - move
        y[11] -= hip + move
        y[3] += bend
        y[12] -= bend
        y[4] += ankle + move
        y[13] -= ankle - move
        y[5] += limit(gate * (v[33] * lead + v[34] * vel), 0.153)
        bank_cmd = limit(scale * (v[35] * bank + v[36] * sn * lead), 0.093)
        y[1] += bank_cmd
        y[10] += bank_cmd
        self.old = dev
        return y
