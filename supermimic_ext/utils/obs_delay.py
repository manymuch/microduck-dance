"""Per-env sensor latency augmentation (enable with SM_OBS_DELAY=1).

The 870 g XGO Duck reads its IMU/encoders ~14 ms before inference and the servo-reported joint speed lags
d(pos)/dt by ~20 ms, so the policy sees 1-2 control steps old proprio. Sensor layout (proprio mode):
[projected_gravity(3), gyro(3), q(n), qd(n), last_action(n)]. Per env: gravity/gyro/q are d_p in {0, 1} steps late,
joint velocity d_v in {d_p, d_p + 1}; last_action stays fresh (the runtime feeds back the action it just sent).
"""

from __future__ import annotations

import os

import torch

ENABLED = os.environ.get("SM_OBS_DELAY", "") not in ("", "0")
P_OBS = float(os.environ.get("SM_OBS_DELAY_P", "0.7"))
P_JVEL_EXTRA = float(os.environ.get("SM_JVEL_DELAY_P", "0.6"))
# Optional IMU mounting / calibration error: per-env fixed rotation of gravity and gyro (degrees, uniform +-).
_IMU = [float(v) for v in os.environ.get("SM_IMU_BIAS", "").split(",") if v.strip()]
IMU_PITCH_DEG, IMU_ROLL_DEG = (_IMU + [0.0, 0.0])[:2]


def _bias_rot(b: int, device) -> torch.Tensor:
  p = torch.deg2rad((torch.rand(b, device=device) * 2 - 1) * IMU_PITCH_DEG)
  r = torch.deg2rad((torch.rand(b, device=device) * 2 - 1) * IMU_ROLL_DEG)
  cp, sp, cr, sr = torch.cos(p), torch.sin(p), torch.cos(r), torch.sin(r)
  z, o = torch.zeros_like(p), torch.ones_like(p)
  ry = torch.stack([torch.stack([cp, z, sp], -1), torch.stack([z, o, z], -1), torch.stack([-sp, z, cp], -1)], -2)
  rx = torch.stack([torch.stack([o, z, z], -1), torch.stack([z, cr, -sr], -1), torch.stack([z, sr, cr], -1)], -2)
  return ry @ rx


class SensorDelay:
  def __init__(self) -> None:
    self.ring: torch.Tensor | None = None  # (B, 3, D): [t, t-1, t-2]
    self.d_p: torch.Tensor | None = None
    self.d_v: torch.Tensor | None = None
    self.rot: torch.Tensor | None = None  # (B, 3, 3) IMU mounting error, None when SM_IMU_BIAS is unset

  def _sample(self, b: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    d_p = (torch.rand(b, device=device) < P_OBS).long()
    d_v = d_p + (torch.rand(b, device=device) < P_JVEL_EXTRA).long()
    return d_p, d_v

  def reset(self, sensor: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """(Re)fill the ring with ``sensor`` for all envs (mask None) or the masked envs; resample their lags."""
    b = sensor.shape[0]
    d_p, d_v = self._sample(b, sensor.device)
    fill = sensor.unsqueeze(1).expand(b, 3, sensor.shape[-1])
    rot = _bias_rot(b, sensor.device) if (IMU_PITCH_DEG or IMU_ROLL_DEG) else None
    if self.ring is None or mask is None or self.ring.shape != fill.shape:
      self.ring, self.d_p, self.d_v, self.rot = fill.clone(), d_p, d_v, rot
    else:
      m = mask.bool().view(-1)
      self.ring = torch.where(m.view(-1, 1, 1), fill, self.ring)
      self.d_p = torch.where(m, d_p, self.d_p)
      self.d_v = torch.where(m, d_v, self.d_v)
      if rot is not None:
        self.rot = rot if self.rot is None else torch.where(m.view(-1, 1, 1), rot, self.rot)
    return self.compose()

  def push(self, sensor: torch.Tensor) -> torch.Tensor:
    if self.ring is None or self.ring.shape[0] != sensor.shape[0]:
      return self.reset(sensor)
    self.ring = torch.cat([sensor.unsqueeze(1), self.ring[:, :2]], dim=1)
    return self.compose()

  def compose(self) -> torch.Tensor:
    assert self.ring is not None and self.d_p is not None and self.d_v is not None
    d = self.ring.shape[-1]
    n = (d - 6) // 3
    idx = torch.arange(self.ring.shape[0], device=self.ring.device)
    fresh = self.ring[:, 0]
    lag_p = self.ring[idx, self.d_p]
    lag_v = self.ring[idx, self.d_v]
    out = torch.cat([lag_p[:, : 6 + n], lag_v[:, 6 + n : 6 + 2 * n], fresh[:, 6 + 2 * n :]], dim=-1)
    if self.rot is not None:
      g = (self.rot @ out[:, 0:3].unsqueeze(-1)).squeeze(-1)
      w = (self.rot @ out[:, 3:6].unsqueeze(-1)).squeeze(-1)
      out = torch.cat([g, w, out[:, 6:]], dim=-1)
    return out
