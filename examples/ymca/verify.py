"""Offline package verification. No audio, robot, networking or servo I/O."""

from pathlib import Path
from types import SimpleNamespace as State
import json
import numpy as np
from deploy.runtime.session import Session
from deploy.runtime.timing import START, PERIOD


def require(cond, label):
    if not cond:
        raise ValueError(label)


def fixture(session):
    feedback = State(
        enabled=True,
        command_held=False,
        servo_errors=[0] * 15,
        calibrating=False,
        servo_debugging=False,
        imu_ok=True,
        mask=32767,
        flags=0,
        sample_us=0,
        imu_us=0,
        command_age_us=0,
    )
    return State(
        feedback=feedback,
        filtered=dict(grav=[0.0, 0.0, -1.0], gyro_rad=[0.0] * 3, imu_fusion_ready=True),
        mode="policy",
        arm_pending=False,
        _encoder_alarms={},
        dance_started_at=0.0,
        battery_phase="normal",
        bridge_recovery=False,
        fault_hold=False,
        roller_mode=False,
        rx_time=0.0,
        diagnostic_time=0.0,
        _battery_voltage=lambda now: 7.8,
        _walk_entry=False,
        _hold_entry=False,
        _roulade_recovery_guard=False,
        policy=session.walk,
        walk_policy=session.walk,
        song_policy=session.song,
        stall=State(phase="idle"),
        recovery=State(phase="walk"),
        twist=[0.0] * 3,
    )


def main():
    s = Session()
    timeline = json.loads(Path(__file__).with_name("timeline.json").read_text())
    grid = np.asarray(timeline["tempo"]["beats_s"])
    require(
        len(grid) == 489 and np.max(abs(grid - (0.165 + np.arange(489) * PERIOD))) < 0.000051,
        "beat grid",
    )
    chants = timeline["chants"]
    require(len(chants) == 14, "chant count")
    events = s.song.perf.script.mouth_events
    letters = [e for e in events if e["kind"] == "letter"]
    require(len(letters) == len(s.flashes) == 56, "letter cues")
    for i, c in enumerate(chants):
        require(
            c["head_yaw_sign"] == [1, -1, 1, -1]
            and "".join(x["letter"] for x in c["letters"]) == "YMCA",
            "chant order",
        )
        for k, letter in enumerate(c["letters"]):
            j = 4 * i + k
            t = grid[letter["beat"]]
            lo, hi = s.flashes[j]
            require(
                abs(lo - t) < 0.00011
                and abs(hi - lo - PERIOD / 2) < 0.00011
                and abs(letters[j]["t"] - t) < 0.00011,
                "LED/beak",
            )
    for e in events:
        require(
            s.song.mouth_deg(e["t"] + e["open_s"] - e["lead_s"]) >= e["deg"] - 0.01, "missing beak cue"
        )
    host = fixture(s)
    q = s.walk.default_deg
    s.start(host, 0.0)
    beats = [set(), set()]
    yaw = []
    flashes = 0
    for i in range(11409):
        t = i / 50
        host.rx_time = t
        light = s.light
        targets = s.tick(host, t, t, q, [0.0] * 15)
        require(targets is not None and -3 <= targets[14] <= 30, "targets")
        s.sent(t)
        flashes += int(s.light and not light)
        yaw.append(targets[12])
        j = s.song.perf.pol.step_owner
        if j is not None and 0 <= t - START[j] < 12 * PERIOD:
            beats[j].add(int((t - START[j]) / PERIOD))
    require(all(b == set(range(12)) for b in beats), "step coverage")
    require(flashes == 56, "LED edges")
    for chant in chants:
        # Compare ordered extrema within each beat. Peak time varies with balance feedback.
        peaks = []
        for k, letter in enumerate(chant["letters"]):
            start = letter["t_grid_s"]
            samples = yaw[round(start * 50) : round((start + PERIOD) * 50)]
            peaks.append((max if k % 2 else min)(samples))
        require(
            min(peaks[1] - peaks[0], peaks[1] - peaks[2], peaks[3] - peaks[2]) > 10, "head alternation"
        )
    host.rx_time = 228.18
    require(
        s.tick(host, 228.18, 228.18, q, [0.0] * 15) is None and s.reason == "completed" and not s.light,
        "finish",
    )
    print("Offline inference passed. 489 beats, 14 chants, 56 flashes, 12 march and 12 travel beats.")
    print("Static feedback checks commands and timing only. See validation/ for physical simulations.")


if __name__ == "__main__":
    main()
