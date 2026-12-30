"""Fast postural reflex. Blend into the already running support target only if fore-aft deviations are growing."""

from .support import bound, ease, Support
import numpy as np


class Reflex(Support):
    def __init__(self, cues, params, home, reflex):
        super().__init__(cues, params, home)
        self.v = list(map(float, reflex))

    def reset(self):
        super().reset()
        self.stress = self.ahead = self.velocity = 0.0
        self.final = None

    def apply(self, i, g, w, a):
        out = super().apply(i, g, w, a)
        v = self.v
        c = self.ref[i]
        gx = float(g[0])
        wy = float(w[1])
        e = gx - v[0] * float(c[24])
        vel = wy - v[1] * float(c[25])
        self.ahead += v[3] * (e + v[2] * vel - self.ahead)
        self.velocity += v[4] * (vel - self.velocity)
        rate = self.ahead
        fwd = rate >= 0.0
        muscle = abs(self.velocity)
        gate = ease((abs(rate) - (v[5] if fwd else v[6])) / v[7], bound)
        gate *= ease((abs(gx) - v[8]) / 0.056, bound)
        hard = ease((abs(gx) - v[9]) / 0.045, bound)
        fast = ease((muscle - v[10]) / 0.75, bound) * ease((abs(rate) - 0.095) / 0.083, bound)
        urgent = max(gate, hard, fast)
        self.stress = max(self.stress * v[11], urgent)
        active = self.stress
        if active > 0.0005:
            walk = self.home + a
            out = out.copy()
            out += active * v[12] * (walk - out)
            out[5:9] += (v[13] - v[12]) * active * (walk[5:9] - self.prev[5:9])
            gain = active if fwd else active * v[22]
            p = bound(rate, -0.23, 0.23)
            vel = bound(self.velocity * 0.115, -0.214, 0.214)
            d = active * bound(e, -0.192, 0.192)
            hip = gain * (p * v[14] + vel * v[15]) + d * v[23]
            foot = gain * (p * v[16] + vel * v[17]) + d * v[24]
            knee = bound(gain * (abs(p) * v[18] + abs(vel) * v[19]), -0.112, 0.17)
            hp = bound(hip + 0.62 * knee, -0.173, 0.173)
            ankle = bound(foot + 0.38 * knee, -0.176, 0.176)
            out[2] += hp
            out[11] -= hp
            out[3] += knee
            out[12] -= knee
            out[4] += ankle
            out[13] -= ankle
            out[5] -= bound(gain * (p * v[20] + vel * v[21]), -0.143, 0.143)
        if self.final is not None:
            gap = active * v[25]
            span = self.span + gap
            out = self.final + np.clip(out - self.final, -span, span)
        self.final = out.copy()
        return out
