"""One song-clock session. The host retains the actuator bus and all interlocks."""

from math import isfinite
from . import load, guard


class Session:
    def __init__(self):
        self.song, self.walk = load()
        self.active = False
        self.light = False
        self.last_time = None
        self.reason = "idle"
        self.flashes = self.song.perf.script.data["led"]["on_off_s"]

    def cancel(self, reason="cancelled"):
        self.active = self.light = False
        self.reason = reason
        self.last_time = None
        self.song.duet_last_sent = None

    def start(self, host, now):
        if self.active:
            raise RuntimeError("Already dancing")
        error = guard(host, now, starting=True)
        if error:
            self.cancel(error)
            raise RuntimeError(error)
        self.song.song_time = 0.0
        if host.walk_policy is not self.walk:
            raise RuntimeError("Use the same live Walk instance for balance")
        # Keep the real Walk history and action filter through both handoffs.
        self.song.reset_action_filter()
        self.active = True
        self.reason = "running"
        self.song.duet_last_sent = now

    def tick(self, host, now, elapsed, angles_deg, vels_deg):
        """Return targets in motor order. None ends ownership, including on cancellation."""
        if not self.active:
            return None
        try:
            if host.song_policy is not self.song:
                raise RuntimeError("Lost song ownership")
            error = guard(host, now)
            if error:
                raise RuntimeError(error)
            if (
                not isfinite(now)
                or not isfinite(elapsed)
                or (self.last_time is None and elapsed > 0.25)
                or elapsed < 0
                or (self.last_time is not None and not 0 < elapsed - self.last_time <= 0.0800001)
            ):
                raise RuntimeError("Invalid song clock")
            if elapsed >= self.song.duration_s:
                self.cancel("completed")
                return None
            if (
                len(angles_deg) != 15
                or len(vels_deg) != 15
                or not all(map(isfinite, (*angles_deg, *vels_deg)))
            ):
                raise ValueError("Invalid motor feedback")
            self.song.song_time = elapsed
            obs = host.filtered
            target = self.song.infer(obs["grav"], obs["gyro_rad"], angles_deg, vels_deg)
            if (
                self.song.perf.pol.step_blocked is not None
                or len(target) != 15
                or not all(map(isfinite, target))
            ):
                raise RuntimeError("Missing step controller or invalid targets")
            self.last_time = elapsed
            self.light = any(lo <= elapsed < hi for lo, hi in self.flashes)
            return target
        except Exception as exc:
            self.cancel(str(exc))
            raise

    def sent(self, now):
        """Acknowledge actual dispatch, never just successful inference."""
        if self.active:
            self.song.duet_last_sent = now
