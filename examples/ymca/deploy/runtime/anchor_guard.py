"""Transient assistance from the existing Walk support. No new actor invocation.
This variant never changes the time base, torque, a safety threshold, or the action selected by the user.
"""

import numpy as np
from .timing import PERIOD, START


def smooth(s):
    s = min(1.0, max(0.0, s))
    return s * s * (3.0 - 2.0 * s)


class Anchor:
    def __init__(self, par, wh, ph):
        self.v = par
        self.home = wh - ph
        self.limits = np.radians([par[9]] * 5 + [par[10]] * 4 + [par[9]] * 5)
        self.reset()

    def reset(self):
        self.gain = self.fore = self.speed = self.hazard = 0.0
        self.last = None
        self.until = -1.0
        self.t = -1.0
        self.ticks = self.stops = self.peak = 0

    def before(self, t, g, w, head):
        v = self.v
        dt = 0.02 if self.t < 0.0 else max(0.0, min(0.08, t - self.t))
        self.t = t
        u = t - START[int(t > 100.0)]
        # No overlap with the learned lift windows. Allow help once both feet have returned.
        if -1.52 < u < 12 * PERIOD + 0.46:
            self.gain = self.fore = self.speed = self.hazard = 0.0
            self.until = -1.0
            self.last = None
            return head
        gp = float(g[0])
        wy = float(w[1])
        self.fore += 0.64 * (gp - self.fore)
        self.speed += 0.56 * (max(-3.0, min(3.0, wy)) - self.speed)
        ahead = self.fore + v[0] * self.speed
        measure = abs(ahead)
        boundary = v[1] if ahead > 0.0 else v[2]
        danger = (measure > boundary and abs(gp) > v[3] and gp * ahead > 0.0) or abs(gp) > v[4]
        if danger:
            if t >= self.until:
                self.stops += 1
            self.until = t + v[5]
        # Hold through the reverse swing. Release only after upright and under control.
        if t < self.until or (self.gain > 0.73 and (abs(gp) > 0.127 or abs(self.speed) > 1.25)):
            self.gain = min(1.0, self.gain + dt / v[6])
        else:
            self.gain = max(0.0, self.gain - dt / v[7])
        self.hazard = smooth(self.gain) * smooth((-1.54 - u) / 0.62 if u < 0.0 else (u - 6.04) / 0.42)
        if self.hazard <= 0.0:
            return head
        self.ticks += 1
        self.peak = max(self.peak, self.hazard)
        return [(1.0 - v[8] * self.hazard) * float(x) for x in head]

    def after(self, ctrl, act):
        mix = self.hazard
        if mix > 0.0:
            support = act + self.home
            y = ctrl + mix * (support - ctrl)
            y[5:9] += mix * (self.v[11] - 1.0) * (support[5:9] - ctrl[5:9])
            if self.last is not None:
                # Keep the lead-in and handback bounded, especially the heavy head.
                step = self.limits
                y = self.last + np.clip(y - self.last, -step, step)
            ctrl = y
        self.last = ctrl.copy()
        return ctrl
