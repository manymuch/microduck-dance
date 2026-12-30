"""Stance protection during a single-stepping phrase. No changes to the phase clock.
Inputs are the real tilt and gyro, reference, measured angles and the actor output.
The sensor version is never written to a global variable or to Walk.
"""

from math import sin, cos, pi, radians
from .timing import START, PERIOD


def cap(x, a):
    return min(a, max(-a, x))


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


class Brace:
    def __init__(self, j, v, ref):
        self.start = START[j]
        self.which = j
        self.v = tuple(float(h) for h in v)
        self.ref = ref.ref
        self.off = ref.first
        self.reset()

    def reset(self):
        self.tilt = self.rate = self.stance = self.filt = 0.0
        self.sway = 0.0

    def apply(self, i, g, w, q, y):
        v = self.v
        b = (0.02 * i - self.start) / PERIOD
        if b < -1.35 or b >= 14.0:
            return y
        sign = sin(pi * (b - v[6]))
        wave = cos(2.0 * pi * (b - v[6]))
        x = self.ref[i - self.off]
        # The IMU predicts loss of fore/aft balance. Estimate the motion of the support
        # foot from the two leg encoders even when the other foot is tilted.
        p = cap(float(g[0]) - v[0] * float(x[0]), 0.25)
        wy = cap(float(w[1]) - v[1] * float(x[4]), 3.0)
        a = radians(-q[2] + q[3] - q[4]) + float(x[8] - x[9] + x[10])
        c = radians(q[7] - q[8] + q[9]) - float(x[17] - x[18] + x[19])
        slope = 0.5 * (a + c + (c - a) * sign)
        self.tilt += v[2] * (p - self.tilt)
        self.rate += v[3] * (wy - self.rate)
        self.stance += v[4] * (cap(slope, 0.19) - self.stance)
        self.sway += v[2] * (
            cap(float(g[1]) - float(x[1]) - 0.077 * (float(w[0]) - float(x[3])), 0.2) - self.sway
        )
        dp = cap(0.097 * self.rate, 0.18)
        guess = cap((1.0 - v[5]) * self.tilt + v[5] * self.stance + v[7] * dp, 0.241)
        self.filt += v[8] * (guess - self.filt)
        tilt = self.filt
        alert = smooth((abs(tilt) - v[9]) / 0.109)
        # End a specialist by smoothly returning the original Walk to full authority.
        gate = smooth((b + 0.86) / 1.15) * smooth((13.92 - b) / 1.22)
        trail = smooth((b - 5.4) / 1.85) * self.which
        setting = (1.0 - trail) * v[10] + trail * v[11]
        scale = gate * setting
        gain = scale * (v[12] + alert * (1.0 - v[12]))
        push = tilt * gain
        brace = dp * gain
        # Positive increments lift the body away from a forward tip relative to the stance leg.
        hip = v[13] * push + v[14] * brace + v[15] * gain * self.stance
        foot = v[16] * push + v[17] * brace + v[18] * gain * self.stance
        knee = cap(v[19] * abs(push) + v[20] * push + v[21] * brace, 0.095)
        hip += push * (v[22] * wave + v[23] * trail)
        foot += push * (v[24] * wave + v[25] * trail)
        step = cap((v[26] * push + v[27] * brace) * sign, 0.070)
        sway = cap((v[28] * self.sway * gain + v[29] * push * sign), 0.056)
        leg = cap(hip + 0.62 * knee, 0.12)
        ankle = cap(foot + 0.38 * knee, 0.13)
        y[2] += leg - step
        y[11] -= leg + step
        y[3] += knee
        y[12] -= knee
        y[4] += ankle + step
        y[13] -= ankle - step
        y[1] += sway
        y[10] += sway
        y[5] += cap(v[30] * push + v[31] * brace, 0.10)
        return y
