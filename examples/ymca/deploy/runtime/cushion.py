"""Stabilize the last backward strides without shortening the song or shifting the phase clock.
All inputs belong to the active specialist and the live IMU / joint encoder stream.
"""

import math
from .timing import START, PERIOD


def s(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def cap(x, hi):
    return min(hi, max(-hi, x))


class Cushion:
    def __init__(self, v, expert, home):
        self.v = [float(x) for x in v]
        self.ref = expert.ref
        self.anchor = self.ref[:, 34:] + expert.offset - home
        self.off = expert.first
        self.clear()

    def clear(self):
        self.fwd = self.speed = self.pressure = self.delay = 0.0

    def step(self, i, g, w, q, u):
        v = self.v
        b = (0.02 * i - START[1]) / PERIOD
        if b < -0.75 or b >= 14.14:
            return u
        reverse = s((b - 4.85) / 1.25)
        danger_zone = s((b - 8.0) / 2.6)
        plant = s((b - 11.05) / 0.78)
        stop = s((b - 11.82) / 0.64)
        mask = s((b + 0.75) / 1.10) * s((14.14 - b) / 1.21)
        sn = math.sin(math.pi * b)
        k = i - self.off
        r = self.ref[k]
        # Real commanded stance is not available to simulation as an oracle.
        # The baseline is the fixed actor's nominal phase path.
        expected = self.anchor[k]
        pitch = cap(float(g[0]) - v[0] * float(r[0]), 0.24)
        dpitch = cap(0.089 * (float(w[1]) - v[1] * float(r[4])), 0.30)
        self.fwd += v[2] * (pitch - self.fwd)
        self.speed += v[3] * (dpitch - self.speed)
        lead = cap(self.fwd + v[4] * self.speed, 0.256)
        alarm = s((abs(lead) - v[5]) / 0.130)
        self.pressure = max(self.pressure * 0.908, alarm)
        # q is in physical servo order, r is in the policy's 5+4+5 order.
        knee = 0.5 * (math.radians(q[3] - q[8]) - float(r[9] - r[18]))
        ankle = 0.5 * (math.radians(q[4] - q[9]) - float(r[10] - r[19]))
        lost = cap(ankle - 0.38 * knee, 0.155)
        self.delay += 0.37 * (lost - self.delay)
        heel = cap(float(g[1] - r[1]) - 0.068 * float(w[0] - r[3]), 0.163)
        wave = math.cos(math.pi * b)
        # Reference-relative softening prevents the additional action gain from
        # feeding a delayed, large corrective movement into the opposite stance.
        amt = mask * cap(
            v[6]
            + v[7] * reverse
            + v[8] * danger_zone
            + v[9] * plant
            + v[10] * stop
            + v[11] * self.pressure,
            0.68,
        )
        out = u + amt * (expected - u)
        shift = reverse * (1.0 - stop) * (0.32 + 0.68 * danger_zone)
        on = mask * (v[12] + (1.0 - v[12]) * reverse)
        hip = on * (
            lead * v[13]
            + self.speed * v[14]
            + self.delay * v[15]
            + danger_zone * (v[16] * lead + v[17] * self.speed)
        )
        foot = on * (
            lead * v[18]
            + self.speed * v[19]
            + self.delay * v[20]
            + danger_zone * (v[21] * lead + v[22] * self.speed)
        )
        # During the last step keep some knee flexion so the hips can brake.
        load = shift * v[23] + plant * v[24] + stop * v[25]
        suspend = cap(load * mask + on * (abs(lead) * v[26] + self.speed * v[27]), 0.173)
        pitch_cmd = mask * (v[28] * shift + v[29] * plant + v[30] * stop) + hip
        ankle_cmd = mask * (v[31] * shift + v[32] * plant + v[33] * stop) + foot
        pair = cap(mask * shift * (v[34] * sn + v[35] * wave + v[36] * lead * sn + v[37] * heel), 0.063)
        side = cap(on * (v[38] * heel + v[39] * lead * sn + v[40] * shift * sn), 0.065)
        head = cap(
            on * (v[41] * lead + v[42] * self.speed + v[43] * self.pressure + v[44] * plant), 0.166
        )
        # Positive hip and knee increments mirror across the two actuator banks.
        a = cap(pitch_cmd + 0.61 * suspend, 0.14)
        f = cap(ankle_cmd + 0.39 * suspend, 0.14)
        out[2] += a - pair
        out[11] -= a + pair
        out[3] += suspend
        out[12] -= suspend
        out[4] += f + pair
        out[13] -= f - pair
        out[1] += side
        out[10] += side
        out[5] += head
        return out
