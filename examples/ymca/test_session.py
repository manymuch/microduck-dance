"""Exercise transport boundaries without connecting to a robot."""

import tempfile
import unittest
import shutil
from pathlib import Path
from unittest.mock import patch
from verify import Session, fixture
from deploy import runtime


class Checks(unittest.TestCase):
    def setUp(self):
        self.s = Session()
        self.host = fixture(self.s)
        self.q = self.s.walk.default_deg
        self.vel = [0.0] * 15

    def tick(self, t):
        self.host.rx_time = t
        return self.s.tick(self.host, t, t, self.q, self.vel)

    def test_cancel_during_chant(self):
        self.s.start(self.host, 0.0)
        for i in range(2640):
            t = i / 50
            self.tick(t)
            self.s.sent(t)
        self.assertTrue(self.s.light)
        self.s.cancel()
        self.assertIsNone(self.tick(53.0))
        self.assertFalse(self.s.light)
        self.s.start(self.host, 53.0)
        self.assertIsNotNone(self.s.tick(self.host, 53.0, 0.0, self.q, self.vel))

    def test_warm_walk_and_clock(self):
        w = self.s.walk
        for _ in range(20):
            w.infer([0, 0, -1], [0, 0, 0], self.q, self.vel)
        before = (w.hist.copy(), w.prev_action.copy(), w._act_filt.copy())
        self.s.start(self.host, 0.0)
        self.assertFalse(w.hist_empty)
        for actual, expected in zip((w.hist, w.prev_action, w._act_filt), before):
            self.assertTrue((actual == expected).all())
        self.tick(0.0)
        self.s.sent(0.0)
        with self.assertRaises(RuntimeError):
            self.tick(0.0)
        self.assertFalse(self.s.active)

    def test_inhibit(self):
        h = self.host
        for obj, key, bad in [
            (h, "battery_phase", "low"),
            (h, "fault_hold", True),
            (h, "arm_pending", True),
            (h, "roller_mode", True),
            (h, "rx_time", -0.1),
            (h, "twist", [0.1, 0.0, 0.0]),
            (h.feedback, "servo_errors", [0x20] + [0] * 14),
            (h.feedback, "mask", 0),
            (h.feedback, "imu_ok", False),
            (h.feedback, "command_age_us", 100001),
        ]:
            with self.subTest(key=key), patch.object(obj, key, bad), self.assertRaises(RuntimeError):
                self.s.start(h, 0.0)
        self.assertFalse(self.s.active)

    def test_alarm_and_stale_dispatch(self):
        for event in ["tilt", "overcurrent", "missed_send", "bad_angle", "cancelled_owner"]:
            self.setUp()
            h = self.host
            self.s.start(h, 0.0)
            self.tick(0.0)
            if event == "tilt":
                h.filtered["grav"] = [0.8, 0.0, -0.6]
            if event == "overcurrent":
                h.feedback.servo_errors[10] = 0x20
            if event == "bad_angle":
                self.vel[0] = float("nan")
            if event == "cancelled_owner":
                h.song_policy = None
            if event == "missed_send":
                for i in range(1, 4):
                    self.tick(i / 50)
            with self.subTest(event=event), self.assertRaises((ValueError, RuntimeError)):
                self.tick(0.1 if event == "missed_send" else 0.02)
            self.assertFalse(self.s.active)
            self.assertIsNone(self.tick(0.12))

    def test_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "deploy"
            shutil.copytree(runtime.BASE, root)
            shutil.copy2(runtime.BASE.parent / "timeline.json", root.parent)
            with patch.object(runtime, "BASE", root):
                runtime.load()
                target = root / "models/dance.onnx"
                target.write_bytes((root / "models/steps.onnx").read_bytes())
                with self.assertRaises(ValueError):
                    runtime.load()
                target.unlink()
                with self.assertRaises((ValueError, FileNotFoundError)):
                    runtime.load()
                (root / "manifest.json").write_text("{}")
                with self.assertRaises(ValueError):
                    runtime.load()


if __name__ == "__main__":
    unittest.main()
