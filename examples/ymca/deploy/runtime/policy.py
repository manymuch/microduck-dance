"""ONNX policy adapter matching the Raspberry Pi deployment math."""

from __future__ import annotations
import math
from pathlib import Path
from typing import Optional
import numpy as np
from .rl_core import (
    ACTION_SCALE,
    ACTION_ALPHA,
    ACTION_ALPHA_HEAD,
    OBS_DIM,
    ACTION_DIM,
    State,
    build_obs as make_obs,
    action_to_deg as deg_from_action,
)

PYTHON_DIR = Path(__file__).resolve().parent


def default_onnx() -> Optional[Path]:
    p = PYTHON_DIR.parent / "models" / "walk.onnx"
    return p if p.is_file() else None


class Policy:
    def __init__(self):
        self.action_scale = ACTION_SCALE
        self.action_alpha = ACTION_ALPHA
        self.action_alpha_head = ACTION_ALPHA_HEAD
        self.unload()

    @property
    def loaded(self):
        return self.session is not None

    @property
    def default_deg(self):
        key = self.home_deg.tobytes()
        cached = getattr(self, "_default_deg_cache", None)
        if cached is None or cached[0] != key:
            cached = (key, tuple(self.action_to_deg(np.zeros(ACTION_DIM, dtype=np.float32))))
            self._default_deg_cache = cached
        return list(cached[1])

    def unload(self):
        self.session = None
        self.in_name = self.file = ""
        self.home_deg = None
        self.center_after_stand = False
        self.obs_history = 1
        self.obs_frame_size = OBS_DIM
        self.obs_history_order = "oldest_first"
        self._frame = np.empty(OBS_DIM, dtype=np.float32)
        self.hist = np.empty((1, OBS_DIM), dtype=np.float32)
        self._obs = np.empty(OBS_DIM, dtype=np.float32)
        self.reset_action_filter()

    def load(self, path=None):
        self.unload()
        p = Path(path) if path else default_onnx()
        if p is None:
            return False, "default model walk.onnx was not found"
        if not p.is_file():
            p = PYTHON_DIR.parent / "models" / p.name
        if not p.is_file():
            return False, f"not found: {p}"
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess = ort.InferenceSession(
                str(p), sess_options=options, providers=["CPUExecutionProvider"]
            )
            inputs, outputs = sess.get_inputs(), sess.get_outputs()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError("model must have one observation input and one action output")
            inp, out = inputs[0], outputs[0]
            metadata = sess.get_modelmeta().custom_metadata_map
            history = int(metadata.get("obs_history", "1"))
            frame_size = int(metadata.get("obs_frame_size", str(OBS_DIM)))
            order = metadata.get("obs_history_order", "oldest_first" if history == 1 else None)
            if not 1 <= history <= 64 or frame_size != OBS_DIM or order != "oldest_first":
                raise ValueError(
                    "expected obs_history 1..64, obs_frame_size 61, obs_history_order oldest_first"
                )
            width = history * OBS_DIM
            if (
                len(inp.shape) != 2
                or inp.shape[0] not in (1, None, "batch_size")
                or inp.shape[-1] != width
            ):
                raise ValueError(f"expected observation shape [1,{width}], got {inp.shape}")
            if len(out.shape) != 2 or out.shape[-1] != ACTION_DIM:
                raise ValueError(f"expected action shape [1,14], got {out.shape}")
            home = metadata.get("default_joint_pos")
            if home is None:
                raise ValueError("model metadata default_joint_pos is required; no fallback home pose")
            home = np.array([float(v) for v in home.split(",")], dtype=np.float32)
            if home.shape != (ACTION_DIM,) or not np.isfinite(home).all():
                raise ValueError("default_joint_pos must contain 14 finite radians in policy order")
            self.home_deg = np.rad2deg(home)
            self.center_after_stand = metadata.get("neutral_head_after_stand") == "yaw_roll_v1"
            self.obs_history, self.obs_frame_size, self.obs_history_order = history, frame_size, order
            self.hist = np.empty((history, OBS_DIM), dtype=np.float32)
            self._obs = np.empty(width, dtype=np.float32)
            self.session, self.in_name = sess, inp.name
            self._outputs = [out.name]
            self.file = p.name
            self._feed = {self.in_name: self._obs.reshape(1, width)}
            # Touch all graph arenas before the control loop so the first live
            # switch does not pay cold-session latency.
            result = self.warm(12)
            if result.shape != (1, ACTION_DIM) or not np.isfinite(result).all():
                raise ValueError("model must emit a finite [1,14] action")
        except Exception as exc:
            self.unload()
            return False, str(exc)
        self.reset_action_filter()
        return True, f"{self.file} in={self._obs.size} out=14 history={self.obs_history} threads=1"

    def warm(self, runs: int = 1):
        if not self.loaded:
            return None
        # Warming an idle model must not overwrite live frames or advance history.
        warm_feed = {self.in_name: np.zeros((1, self._obs.size), dtype=np.float32)}
        last = None
        for _ in range(max(1, runs)):
            last = self.session.run(self._outputs, warm_feed)[0]
        return last

    def build_obs(self, grav, gyro_rad, angles_deg, vels_deg, cmd=None, head=None):
        if self.home_deg is None:
            raise RuntimeError("load a policy with home-pose metadata before building observations")
        st = State([0.0] * 3, [0.0] * 3, list(angles_deg), list(vels_deg), list(grav), list(gyro_rad))
        twist = np.zeros(3, dtype=np.float32) if cmd is None else cmd
        head_cmd = np.zeros(4, dtype=np.float32) if head is None else head
        frame = make_obs(st, self.prev_action, twist, head_cmd, out=self._frame, home_deg=self.home_deg)
        if not np.isfinite(frame).all():
            raise ValueError("observation contains NaN or Inf")
        if self.hist_empty:
            self.hist[:] = frame
            self.hist_empty = False
        else:
            self.hist[:-1] = self.hist[1:]
            self.hist[-1] = frame
        self._obs[:] = self.hist.reshape(-1)
        return self._obs

    def infer(self, grav, gyro_rad, angles_deg, vels_deg, cmd=None, head=None, *, action_alphas=None):
        if not self.loaded:
            return None
        self.build_obs(grav, gyro_rad, angles_deg, vels_deg, cmd, head)
        action = self.session.run(self._outputs, self._feed)[0].reshape(ACTION_DIM)
        if not np.isfinite(action).all():
            raise ValueError("model output contains NaN or Inf")
        self.prev_action[:] = action
        if action_alphas is None:
            action_alphas = self.action_alpha, self.action_alpha_head
        leg_alpha, head_alpha = action_alphas
        # Four head joints occupy [5:9]; ID 20 starts the right leg at index 9.
        for sl, alpha in (
            (slice(0, 5), leg_alpha),
            (slice(5, 9), head_alpha),
            (slice(9, 14), leg_alpha),
        ):
            self._act_filt[sl] *= alpha
            self._act_filt[sl] += action[sl] * (1 - alpha)
        return self._act_filt.copy()

    def set_action_alphas(self, *, leg=None, head=None):
        # Validate the complete update first so a bad head value cannot change leg.
        leg = self.action_alpha if leg is None else float(leg)
        head = self.action_alpha_head if head is None else float(head)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (leg, head)):
            raise ValueError("action alpha must be within [0,1]")
        self.action_alpha, self.action_alpha_head = leg, head
        return leg, head

    def reset_action_filter(self):
        self.hist_empty = True
        self.prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._act_filt = np.zeros(ACTION_DIM, dtype=np.float32)

    def action_to_deg(self, action, *, action_scale=None):
        if self.home_deg is None:
            raise RuntimeError("load a policy with home-pose metadata before computing targets")
        scale = self.action_scale if action_scale is None else action_scale
        return deg_from_action(
            np.asarray(action, dtype=np.float32), home_deg=self.home_deg, action_scale=scale
        )
