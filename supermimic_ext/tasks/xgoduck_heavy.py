"""SuperMimic GenCoord task for the 870 g XGO Duck AI build (XgoDuckHeavy).

Combines:
- Upstream LuwuDynamics/xgoduck_rl (a4c78aa) robot_walk_backlash.xml (±1.5° serial gear play, 28 hinges).
- XgoDuckHeavy welded payload boxes (payload_back 55 g [30-85 g], payload_head 24 g [2-45 g]).
- HLS1910 BAM actuator with encoder-through-backlash feedback, voltage sag (7.4-8.0 V), 0-6 step delay,
  and per-env friction randomization (0.9-1.1).
- Duck-scaled tracking tolerances (root_pos 0.05 m, body_pos 0.04 m, lin_vel 0.25 m/s) for a 25 cm biped.
- Hardware-exact 48D actor proprio (gravity, gyro, 14 encoder-through-backlash q_rel, 14 servo qd, 14 last_action).
"""

from __future__ import annotations

import dataclasses
import math
import os
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import mjlab.envs.mdp as mdp
import mujoco
import torch
from bam.mjlab import BamActuator, BamActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.spec_config import CollisionCfg

from supermimic.tasks.env_cfgs import (
  _goal_obs_group,
  joint_pos,
  joint_vel,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)
from supermimic.utils.tracking_reward import TrackingRewardCfg

_WS_ROOT = Path(__file__).resolve().parents[4]
_XGODUCK_DIR = Path(os.environ.get("XGODUCK_ASSETS_DIR", str(_WS_ROOT / "assets/xgoduck")))
XGODUCK_WALK_BACKLASH_XML = _XGODUCK_DIR / "robot_walk_backlash.xml"
_HLS1910_JSON = _XGODUCK_DIR / "params/1910_m6.json"

XGODUCK_STAND_Z = 0.139158
_DEG22 = math.radians(22.0)

XGODUCK_HEAVY_PAYLOAD = {
  "payload_back": ("trunk_base", (-0.065, 0.0, -0.025), (0.036, 0.060, 0.075), 0.055, (0.030, 0.085)),
  "payload_head": ("jaw_soft", (0.0, 0.011, -0.040), (0.030, 0.030, 0.030), 0.024, (0.002, 0.045)),
}

XGODUCK_TRACKED_BODIES = (
  "trunk_base",
  "upper_leg_left",
  "leg",
  "ankle_left",
  "upper_leg_right",
  "leg_2",
  "ankle_right",
  "neck_pitch",
  "jaw_soft",
)

XGODUCK_HOME_JOINT_POS = {
  r"^passive_.*_backlash$": 0.0,
  r"^(?!passive_).*hip_yaw.*": 0.0,
  r"^(?!passive_).*left_hip_roll.*": -0.0873,
  r"^(?!passive_).*right_hip_roll.*": 0.0873,
  r"^(?!passive_).*left_hip_pitch.*": -_DEG22,
  r"^(?!passive_).*right_hip_pitch.*": _DEG22,
  r"^(?!passive_).*left_knee.*": -0.0049,
  r"^(?!passive_).*right_knee.*": 0.0049,
  r"^(?!passive_).*left_ankle.*": _DEG22,
  r"^(?!passive_).*right_ankle.*": -_DEG22,
  r"^(?!passive_).*neck_pitch.*": 0.3491,
  r"^(?!passive_).*head_pitch.*": 0.3491,
  r"^(?!passive_).*head_yaw.*": 0.0,
  r"^(?!passive_).*head_roll.*": 0.0,
}

XGODUCK_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot_collision$",),
  contype=1,
  conaffinity=0,
  condim=3,
  priority=1,
  friction=(1.0,),
)

XGODUCK_REWARD_CFG = TrackingRewardCfg(
  root_pos_std=0.05,
  root_ori_std=0.35,
  body_pos_std=0.04,
  body_ori_std=0.40,
  body_lin_vel_std=0.25,
  body_ang_vel_std=3.14,
  action_rate_weight=0.25,
  joint_limit_weight=2.0,
)


class FrictionDRBamActuator(BamActuator):
  def initialize(self, mj_model, model, data, device) -> None:
    super().initialize(mj_model, model, data, device)
    self.friction_scale = torch.ones_like(self.kp_scale)
    self.default_friction_scale = self.friction_scale.clone()
    act = self._bam_model.actuator
    if hasattr(act, "default_max_velocity") and not hasattr(act, "q_target_smooth"):
      act.q_target_smooth = 0.0

  def _compute_friction_budget(self, motor_torque, external_torque, stribeck_coeff):
    base = super()._compute_friction_budget(motor_torque, external_torque, stribeck_coeff)
    fs = getattr(self, "friction_scale", None)
    return base if fs is None else base * fs

  def set_friction_scale(self, env_ids, friction_scale: torch.Tensor) -> None:
    self.friction_scale[env_ids] = friction_scale

  def reset_friction_scale(self, env_ids) -> None:
    self.friction_scale[env_ids] = self.default_friction_scale[env_ids]


class BacklashEncoderBamActuator(FrictionDRBamActuator):
  def initialize(self, mj_model, model, data, device) -> None:
    super().initialize(mj_model, model, data, device)
    name_to_local = {n: i for i, n in enumerate(self.entity.joint_names)}
    ids, mask = [], []
    for name in self._target_names:
      bl_id = name_to_local.get(f"passive_{name}_backlash")
      ids.append(0 if bl_id is None else bl_id)
      mask.append(0.0 if bl_id is None else 1.0)
    self._backlash_joint_ids = torch.tensor(ids, dtype=torch.long, device=device)
    self._backlash_mask = torch.tensor(mask, dtype=torch.float32, device=device)

  def get_command(self, data) -> ActuatorCmd:
    cmd = super().get_command(data)
    pos = cmd.pos + data.joint_pos[:, self._backlash_joint_ids] * self._backlash_mask
    return dataclasses.replace(cmd, pos=pos)


@dataclass(kw_only=True)
class BacklashEncoderBamActuatorCfg(BamActuatorCfg):
  def build(self, entity, target_ids, target_names) -> BacklashEncoderBamActuator:
    return BacklashEncoderBamActuator(self, entity, target_ids, target_names)


def _get_heavy_walk_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(XGODUCK_WALK_BACKLASH_XML))
  for geom in spec.geoms:
    if not geom.name:
      geom.contype = 0
      geom.conaffinity = 0
  for name, (parent, pos, (sx, sy, sz), mass, _) in XGODUCK_HEAVY_PAYLOAD.items():
    body = spec.body(parent).add_body(name=name, pos=list(pos))
    body.mass = mass
    body.inertia = [
      mass / 12.0 * (sy * sy + sz * sz),
      mass / 12.0 * (sx * sx + sz * sz),
      mass / 12.0 * (sx * sx + sy * sy),
    ]
    body.explicitinertial = True
  return spec


def make_xgoduck_heavy_robot_cfg() -> EntityCfg:
  act_cfg = BacklashEncoderBamActuatorCfg(
    json_path=str(_HLS1910_JSON),
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=5.0,
    vin_range=(7.4, 8.0),
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=7.0,
    delay_min_lag=0,
    delay_max_lag=6,
  )
  return EntityCfg(
    spec_fn=_get_heavy_walk_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, XGODUCK_STAND_Z),
      joint_pos=deepcopy(XGODUCK_HOME_JOINT_POS),
      joint_vel={".*": 0.0},
    ),
    collisions=(XGODUCK_COLLISION,),
    articulation=EntityArticulationInfoCfg(
      actuators=(act_cfg,),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
  del env, env_ids


def randomize_bam_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  scale_range: tuple[float, float] = (0.9, 1.1),
  per_joint: bool = False,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)
  asset: Entity = env.scene[asset_cfg.name]
  lo, hi = scale_range
  for act in asset.actuators:
    if isinstance(act, FrictionDRBamActuator):
      act.reset_friction_scale(env_ids)
      width = act.friction_scale.shape[1] if per_joint else 1
      samples = torch.rand(len(env_ids), width, device=env.device) * (hi - lo) + lo
      act.set_friction_scale(env_ids, samples)


def _resolve_backlash_pairs(env: ManagerBasedRlEnv, asset_name: str = "robot"):
  cache = getattr(env, "_xgoduck_bl_cache", None)
  if cache is None:
    asset = env.scene[asset_name]
    names = list(asset.joint_names)
    idx = {n: i for i, n in enumerate(names)}
    sids = [i for i, n in enumerate(names) if not n.startswith("passive_")]
    bids = [idx.get(f"passive_{names[i]}_backlash", 0) for i in sids]
    mask = [1.0 if f"passive_{names[i]}_backlash" in idx else 0.0 for i in sids]
    cache = (
      torch.tensor(sids, dtype=torch.long, device=env.device),
      torch.tensor(bids, dtype=torch.long, device=env.device),
      torch.tensor(mask, dtype=torch.float32, device=env.device),
    )
    env._xgoduck_bl_cache = cache
  return cache


def xgoduck_encoder_joint_pos_rel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """14-servo encoder-through-backlash position relative to HOME (+ encoder_bias)."""
  asset = env.scene[asset_cfg.name]
  sids, bids, mask = _resolve_backlash_pairs(env, asset_cfg.name)
  q = asset.data.joint_pos
  q_enc = q[:, sids] + q[:, bids] * mask
  q_rel = q_enc - asset.data.default_joint_pos[:, sids]
  if hasattr(asset.data, "encoder_bias") and asset.data.encoder_bias is not None:
    q_rel = q_rel + asset.data.encoder_bias[:, sids]
  return q_rel


def xgoduck_servo_joint_vel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """14-servo joint velocities matching the hardware encoder order."""
  asset = env.scene[asset_cfg.name]
  sids, _, _ = _resolve_backlash_pairs(env, asset_cfg.name)
  return asset.data.joint_vel[:, sids]


def xgoduck_heavy_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """SuperMimic GenCoord environment for 870 g XgoDuckHeavy."""
  cfg = make_tracking_env_cfg()
  cfg.sim.mujoco.timestep = 0.005
  cfg.sim.mujoco.iterations = 20
  cfg.sim.mujoco.ls_iterations = 30
  cfg.decimation = 4  # 50 Hz control, 0-6 steps delay = 0-30 ms
  cfg.scene.entities = {"robot": make_xgoduck_heavy_robot_cfg()}
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  act.actuator_names = (r"^(?!passive_).*",)
  act.scale = {r"^(?!passive_).*": 1.0}

  cmd = cfg.commands["motion"]
  assert isinstance(cmd, MotionCommandCfg)
  cmd.anchor_body_name = "trunk_base"
  cmd.body_names = XGODUCK_TRACKED_BODIES
  cmd.pose_range = {
    "x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.002, 0.002),
    "roll": (-0.08, 0.08), "pitch": (-0.08, 0.08), "yaw": (-0.20, 0.20),
  }
  cmd.velocity_range = {
    "x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (-0.04, 0.04),
    "roll": (-0.30, 0.30), "pitch": (-0.30, 0.30), "yaw": (-0.40, 0.40),
  }
  cmd.joint_position_range = (-0.05, 0.05)

  # Sensor-only 48D actor proprio: [projected_gravity(3), base_ang_vel(3), q_enc_rel(14), v_servo(14), last_action(14)]
  cfg.observations["actor"] = ObservationGroupCfg(
    terms={
      "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
      "base_ang_vel": ObservationTermCfg(
        func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
      ),
      "joint_pos": ObservationTermCfg(func=xgoduck_encoder_joint_pos_rel),
      "joint_vel": ObservationTermCfg(func=xgoduck_servo_joint_vel),
      "actions": ObservationTermCfg(func=mdp.last_action),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  # Full 28-joint generalized state for Dynamics & ForwardKinematics
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=root_pos),
      "root_ori": ObservationTermCfg(func=root_ori),
      "joint_pos": ObservationTermCfg(func=joint_pos),
      "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
      "joint_vel": ObservationTermCfg(func=joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  cfg.observations["goal"] = _goal_obs_group()

  # Keep DR events compatible with SimContext + BAM + 870g payloads
  kept_events = {}
  if "foot_friction" in cfg.events:
    ev = deepcopy(cfg.events["foot_friction"])
    ev.params["asset_cfg"].geom_names = r"^(left|right)_foot_collision$"
    ev.params["ranges"] = (0.4, 1.5)
    kept_events["foot_friction"] = ev
  if "base_com" in cfg.events:
    ev = deepcopy(cfg.events["base_com"])
    ev.params["asset_cfg"].body_names = ("trunk_base",)
    ev.params["ranges"] = {0: (-0.006, 0.006), 1: (-0.006, 0.006), 2: (-0.008, 0.008)}
    kept_events["base_com"] = ev
  if "encoder_bias" in cfg.events:
    ev = deepcopy(cfg.events["encoder_bias"])
    ev.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    ev.params["bias_range"] = (-0.015, 0.015)
    kept_events["encoder_bias"] = ev
  if "push_robot" in cfg.events and not play:
    ev = deepcopy(cfg.events["push_robot"])
    ev.params["velocity_range"] = cmd.velocity_range
    kept_events["push_robot"] = ev

  kept_events["expand_bam_friction_fields"] = EventTermCfg(
    func=expand_bam_friction_fields, mode="startup"
  )
  kept_events["bam_friction"] = EventTermCfg(
    func=randomize_bam_friction,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "scale_range": (1.0, 1.0) if play else (0.9, 1.1),
    },
  )
  if not play:
    for pname, (_, _, _, _, rng) in XGODUCK_HEAVY_PAYLOAD.items():
      kept_events[f"{pname}_mass"] = EventTermCfg(
        func=dr.body_mass,
        mode="startup",
        params={
          "asset_cfg": SceneEntityCfg("robot", body_names=(pname,)),
          "operation": "abs",
          "ranges": rng,
        },
      )
  cfg.events = kept_events

  # Duck-scaled real-sim tracking rewards (mirroring XGODUCK_REWARD_CFG used in WM)
  r = cfg.rewards
  r.pop("self_collisions", None)
  r["motion_global_root_pos"].params["std"] = XGODUCK_REWARD_CFG.root_pos_std
  r["motion_global_root_ori"].params["std"] = XGODUCK_REWARD_CFG.root_ori_std
  r["motion_body_pos"].params["std"] = XGODUCK_REWARD_CFG.body_pos_std
  r["motion_body_ori"].params["std"] = XGODUCK_REWARD_CFG.body_ori_std
  r["motion_body_lin_vel"].params["std"] = XGODUCK_REWARD_CFG.body_lin_vel_std
  r["motion_body_ang_vel"].params["std"] = XGODUCK_REWARD_CFG.body_ang_vel_std
  r["action_rate_l2"].weight = -XGODUCK_REWARD_CFG.action_rate_weight
  r["joint_limit"].weight = -XGODUCK_REWARD_CFG.joint_limit_weight
  r["joint_limit"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))

  # Attach WM tracking reward scale config so GenCoordRepresentation picks it up automatically
  cfg._sm_reward_cfg = XGODUCK_REWARD_CFG

  cfg.terminations.pop("ee_body_pos", None)
  cfg.terminations["anchor_pos"].params["threshold"] = 0.045
  cfg.terminations["anchor_ori"].params["threshold"] = 0.65

  cfg.viewer.body_name = "trunk_base"
  cfg.viewer.distance = 0.75
  cfg.viewer.elevation = -14.0

  if play:
    cfg.episode_length_s = int(1e9)
    cmd.pose_range = {}
    cmd.velocity_range = {}
    cmd.joint_position_range = (0.0, 0.0)
    cmd.sampling_mode = "start"

  return cfg


def xgoduck_unified_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Wide-mass XgoDuck env spanning stock 791g, 870g Heavy, and 910g CNC builds."""
  cfg = xgoduck_heavy_gencoord_env_cfg(play=play)
  if not play:
    cfg.events["payload_back_mass"].params["ranges"] = (0.0, 0.095)
    cfg.events["payload_head_mass"].params["ranges"] = (0.0, 0.045)
  cfg.terminations["anchor_pos"].params["threshold"] = 0.050
  return cfg


XGODUCK_REAL_V2_REWARD_CFG = TrackingRewardCfg(
  root_pos_std=0.05,
  root_ori_std=0.35,
  body_pos_std=0.04,
  body_ori_std=0.40,
  body_lin_vel_std=0.25,
  body_ang_vel_std=3.14,
  action_rate_weight=0.35,
  joint_limit_weight=2.0,
)


def xgoduck_heavy_real_v2_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Real-hardware-calibrated XgoDuckHeavy task (2026-12-03 physical capture DR) with full 37D SimContext."""
  cfg = xgoduck_heavy_gencoord_env_cfg(play=play)
  act_cfg = BacklashEncoderBamActuatorCfg(
    json_path=str(_HLS1910_JSON),
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=5.0,
    vin_range=(7.7, 7.7) if play else (6.5, 8.2),
    vin_drop_gain_range=(0.0, 0.0) if play else (0.0, 0.55),
    vin_min=6.0,
    delay_min_lag=3 if play else 0,
    delay_max_lag=3 if play else 6,
  )
  cfg.scene.entities["robot"].articulation.actuators = (act_cfg,)

  if not play:
    cfg.events["foot_friction"].params["ranges"] = (0.35, 1.50)
    cfg.events["base_com"].params["ranges"] = {0: (-0.010, 0.015), 1: (-0.007, 0.007), 2: (-0.008, 0.008)}
    cfg.events["encoder_bias"].params["bias_range"] = (-0.020, 0.020)
    cfg.events["bam_friction"].params["scale_range"] = (0.80, 1.35)
    cfg.events["bam_friction"].params["per_joint"] = True
    cfg.events["payload_back_mass"].params["ranges"] = (0.015, 0.090)
    cfg.events["payload_head_mass"].params["ranges"] = (0.015, 0.075)

  cfg.rewards["action_rate_l2"].weight = -XGODUCK_REAL_V2_REWARD_CFG.action_rate_weight
  cfg._sm_reward_cfg = XGODUCK_REAL_V2_REWARD_CFG
  cfg._sm_expose_bam_electrical = True
  return cfg


def motion_foot_z_reward(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.008,
  foot_indices: tuple[int, ...] = (3, 6),
) -> torch.Tensor:
  """Sharp Gaussian height tracking on ankle_left (idx 3) & ankle_right (idx 6) to enforce real foot lifts."""
  cmd = env.command_manager.get_term(command_name)
  pred_z = cmd.robot_body_pos_w[:, list(foot_indices), 2]
  tgt_z = cmd.body_pos_w[:, list(foot_indices), 2]
  err = ((pred_z - tgt_z) ** 2).mean(dim=-1)
  return torch.exp(-err / (std ** 2))


XGODUCK_REAL_V3_LIFT_REWARD_CFG = TrackingRewardCfg(
  root_pos_std=0.06,
  root_ori_std=0.45,
  body_pos_std=0.035,
  body_ori_std=0.40,
  body_lin_vel_std=0.25,
  body_ang_vel_std=3.14,
  action_rate_weight=0.30,
  joint_limit_weight=2.0,
  foot_body_indices=(3, 6),   # ankle_left, ankle_right in XGODUCK_TRACKED_BODIES
  foot_z_weight=3.5,
  foot_z_std=0.008,           # 8 mm std -> keeping feet glued on a 28mm lift loses 99.8% of this +3.5 bonus!
)


def xgoduck_heavy_real_v3_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Foot-lifting, real-hardware-hardened XgoDuckHeavy Retro Dance v3 task."""
  cfg = xgoduck_heavy_real_v2_gencoord_env_cfg(play=play)
  rc = XGODUCK_REAL_V3_LIFT_REWARD_CFG
  r = cfg.rewards
  r["motion_global_root_pos"].params["std"] = rc.root_pos_std
  r["motion_global_root_ori"].params["std"] = rc.root_ori_std
  r["motion_body_pos"].params["std"] = rc.body_pos_std
  r["action_rate_l2"].weight = -rc.action_rate_weight
  r["motion_foot_z"] = RewardTermCfg(
    func=motion_foot_z_reward,
    weight=rc.foot_z_weight,
    params={"command_name": "motion", "std": rc.foot_z_std, "foot_indices": rc.foot_body_indices},
  )
  cfg._sm_reward_cfg = rc
  return cfg


XGODUCK_REAL_V4_LAT_REWARD_CFG = replace(XGODUCK_REAL_V2_REWARD_CFG, action_rate_weight=0.70)


def xgoduck_heavy_real_v4_latency_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Latency-calibrated XgoDuckHeavy task from the 2026-12-06 Hips Groove capture.

  The robot's measured loop (IMU/servo read, inference, STM32 hand-off, servo bus) adds 35-50 ms
  before a target reaches the servo, and servo-reported joint speed lags d(pos)/dt by ~20 ms at
  0.4-0.9x scale. RealV2 trained with 0-30 ms, which left the policy a 5-6 Hz limit cycle on hardware.
  """
  cfg = xgoduck_heavy_real_v2_gencoord_env_cfg(play=play)
  act = cfg.scene.entities["robot"].articulation.actuators[0]
  cfg.scene.entities["robot"].articulation.actuators = (
    replace(act, delay_min_lag=9 if play else 4, delay_max_lag=9 if play else 11),
  )
  cfg.rewards["action_rate_l2"].weight = -XGODUCK_REAL_V4_LAT_REWARD_CFG.action_rate_weight
  cfg._sm_reward_cfg = XGODUCK_REAL_V4_LAT_REWARD_CFG
  cfg._sm_jvel_obs_scale_range = None if play else (0.45, 1.05)
  return cfg


def xgoduck_heavy_real_v4_latency_expr_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """RealV4Lat with the RealV2 action-rate weight, so latency robustness does not mute the head/hip groove."""
  cfg = xgoduck_heavy_real_v4_latency_gencoord_env_cfg(play=play)
  cfg.rewards["action_rate_l2"].weight = -XGODUCK_REAL_V2_REWARD_CFG.action_rate_weight
  cfg._sm_reward_cfg = XGODUCK_REAL_V2_REWARD_CFG
  return cfg


# ---------------------------------------------------------------------------------------------------------
# Song v2 (full song): start robustness and step-segment re-entry.
# ---------------------------------------------------------------------------------------------------------
import numpy as np  # noqa: E402
from dataclasses import fields as _dc_fields  # noqa: E402

from mjlab.tasks.tracking.mdp.commands import MotionCommand  # noqa: E402
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_from_euler_xyz, quat_mul  # noqa: E402


def randomize_neck_torque(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  torque_range: tuple[float, float] = (-0.05, 0.22),
  joint_name: str = "neck_pitch",
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Constant neck_pitch torque per episode (+ = head backward). The real AI head sags ~9 deg backward under the
  walk model (2026-12-06 capture: target 24, measured 33 deg); ~0.13 N m reproduces that with the BAM HLS1910."""
  asset: Entity = env.scene[asset_cfg.name]
  if not hasattr(env, "_neck_torque"):
    env._neck_torque = torch.zeros(env.num_envs, 1, device=env.device)
    names = list(asset.joint_names)
    jid = next(i for i, n in enumerate(names) if n == joint_name or n.endswith("/" + joint_name))
    env._neck_dof = int(asset.indexing.joint_v_adr[jid].item())
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  lo, hi = torque_range
  tau = torch.rand(len(env_ids), device=env.device) * (hi - lo) + lo
  env._neck_torque[env_ids, 0] = tau
  env.sim.data.qfrc_applied[env_ids, env._neck_dof] = tau


def motion_anchor_tilt_reward(env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.06) -> torch.Tensor:
  """Yaw-free anchor tilt tracking (body-frame world z of the trunk vs the reference)."""
  cmd = env.command_manager.get_term(command_name)
  g_r = matrix_from_quat(cmd.robot_anchor_quat_w)[:, 2, :]
  g_t = matrix_from_quat(cmd.anchor_quat_w)[:, 2, :]
  return torch.exp(-((g_r - g_t) ** 2).sum(-1) / std**2)


class SongStartMotionCommand(MotionCommand):
  """MotionCommand whose resets also start a share of episodes at song entry frames (song start, step-segment
  ends) from walk-policy standing states, yawed to the
  reference heading +- yaw_noise and placed at the reference root xy."""

  cfg: "SongStartMotionCommandCfg"

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self._entry_lo = torch.tensor([w[0] for w in cfg.entry_windows], dtype=torch.long, device=self.device)
    self._entry_hi = torch.tensor([w[1] for w in cfg.entry_windows], dtype=torch.long, device=self.device)
    self._bank = None
    if cfg.walk_bank and cfg.entry_prob > 0 and len(cfg.entry_windows):
      z = np.load(cfg.walk_bank)
      names = [str(x) for x in z["joint_names"]]
      robot_names = [n.split("/")[-1] for n in self.robot.joint_names]
      if names != robot_names:
        raise ValueError(f"walk bank joints {names} != robot joints {robot_names}")
      self._bank = {k: torch.tensor(z[k], dtype=torch.float32, device=self.device)
                    for k in ("root_pos", "root_quat", "joint_pos", "joint_vel", "root_lin_vel", "root_ang_vel")}
      print(f"[INFO] SongStartMotionCommand: {len(z['joint_pos'])} walk states, entries {cfg.entry_windows}, p={cfg.entry_prob}")
    self.metrics["entry_reset_frac"] = torch.zeros(self.num_envs, device=self.device)

  def _resample_command(self, env_ids: torch.Tensor):
    super()._resample_command(env_ids)
    if self._bank is None or len(env_ids) == 0:
      return
    sel = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.entry_prob]
    self.metrics["entry_reset_frac"][:] = float(len(sel)) / max(1, len(env_ids))
    if len(sel) == 0:
      return
    w = torch.randint(len(self._entry_lo), (len(sel),), device=self.device)
    lo, hi = self._entry_lo[w], self._entry_hi[w]
    frames = lo + (torch.rand(len(sel), device=self.device) * (hi - lo + 1).float()).long()
    frames = torch.minimum(frames, hi).clamp(max=self.motion.time_step_total - 2)
    self.set_time_steps(sel, frames)
    flag = getattr(self._env, "_song_entry_flag", None)
    if flag is not None:  # song v4: SongPushDrag schedules a perturbation shortly after an entry (hand-back / resume)
      flag[sel] = True
    b = torch.randint(self._bank["joint_pos"].shape[0], (len(sel),), device=self.device)
    ref_q = self.body_quat_w[sel, 0]
    w_, x_, y_, z_ = ref_q.unbind(-1)
    yaw = torch.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
    yaw = yaw + (torch.rand(len(sel), device=self.device) * 2 - 1) * self.cfg.yaw_noise
    zero = torch.zeros_like(yaw)
    q_yaw = quat_from_euler_xyz(zero, zero, yaw)
    root_quat = quat_mul(q_yaw, self._bank["root_quat"][b])
    root_pos = self.body_pos_w[sel, 0].clone()
    root_pos[:, 2] = self._bank["root_pos"][b, 2]
    lin = quat_apply(q_yaw, self._bank["root_lin_vel"][b])
    ang = quat_apply(q_yaw, self._bank["root_ang_vel"][b])
    self._write_reference_state_to_sim(sel, root_pos, root_quat, lin, ang, self._bank["joint_pos"][b], self._bank["joint_vel"][b])
    self._pending_forward = True


@dataclass(kw_only=True)
class SongStartMotionCommandCfg(MotionCommandCfg):
  walk_bank: str = ""
  entry_windows: tuple[tuple[int, int], ...] = ()
  entry_prob: float = 0.0
  yaw_noise: float = 0.15

  def build(self, env: ManagerBasedRlEnv) -> SongStartMotionCommand:
    return SongStartMotionCommand(self, env)


XGODUCK_REAL_V5_SONG_REWARD_CFG = replace(XGODUCK_REAL_V2_REWARD_CFG, tilt_weight=1.0, tilt_std=0.06)


def _song_entries_from_env() -> tuple[tuple[int, int], ...]:
  spec = os.environ.get("SM_SONG_ENTRIES", "")
  out = []
  for part in spec.split(","):
    if ":" in part:
      a, b = part.split(":")
      out.append((int(a), int(b)))
  return tuple(out)


def xgoduck_heavy_real_v5_song_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """RealV4LatExpr + song v2 hardening: walk-state resets at song entry frames (SM_SONG_BANK, SM_SONG_ENTRIES
  'lo:hi,...' frames, SM_SONG_ENTRY_P), constant neck torque DR (in sim_ctx), anchor tilt tracking reward."""
  cfg = xgoduck_heavy_real_v4_latency_expr_gencoord_env_cfg(play=play)
  old = cfg.commands["motion"]
  kw = {f.name: getattr(old, f.name) for f in _dc_fields(old) if f.init}
  cfg.commands["motion"] = SongStartMotionCommandCfg(
    **kw,
    walk_bank=os.environ.get("SM_SONG_BANK", "") if not play else "",
    entry_windows=_song_entries_from_env(),
    entry_prob=float(os.environ.get("SM_SONG_ENTRY_P", "0.2")) if not play else 0.0,
  )
  if not play:
    cfg.events["neck_torque"] = EventTermCfg(
      func=randomize_neck_torque, mode="reset",
      params={"torque_range": (-0.05, float(os.environ.get("SM_NECK_TORQUE_MAX", "0.20"))), "asset_cfg": SceneEntityCfg("robot")},
    )
  rc = XGODUCK_REAL_V5_SONG_REWARD_CFG
  cfg.rewards["motion_anchor_tilt"] = RewardTermCfg(
    func=motion_anchor_tilt_reward, weight=rc.tilt_weight, params={"command_name": "motion", "std": rc.tilt_std},
  )
  cfg._sm_reward_cfg = rc
  return cfg


def xgoduck_heavy_real_v5_song_step_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """V5Song + the RealV3 foot-height reward (baked stepping, variant a)."""
  cfg = xgoduck_heavy_real_v5_song_gencoord_env_cfg(play=play)
  rc = replace(XGODUCK_REAL_V5_SONG_REWARD_CFG, foot_body_indices=(3, 6), foot_z_weight=3.5, foot_z_std=0.008)
  cfg.rewards["motion_foot_z"] = RewardTermCfg(
    func=motion_foot_z_reward, weight=rc.foot_z_weight,
    params={"command_name": "motion", "std": rc.foot_z_std, "foot_indices": rc.foot_body_indices},
  )
  cfg._sm_reward_cfg = rc
  return cfg


# ---------------------------------------------------------------------------------------------------------
# Song v3 (full song): planted feet in the dance sections.
# ---------------------------------------------------------------------------------------------------------
def motion_foot_slip_reward(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.04,
  foot_indices: tuple[int, ...] = (3, 6),
) -> torch.Tensor:
  """Horizontal foot speed against the reference's (0 where the v5 reference pins the feet): exp(-|dv_xy|^2 / std^2)."""
  cmd = env.command_manager.get_term(command_name)
  v = cmd.robot_body_lin_vel_w[:, list(foot_indices), :2]
  vt = cmd.body_lin_vel_w[:, list(foot_indices), :2]
  err = ((v - vt) ** 2).sum(-1).mean(-1)
  return torch.exp(-err / std**2)


def motion_head_rel_ori_reward(
  env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.15, head_index: int = 8
) -> torch.Tensor:
  """Head orientation relative to the trunk (anchor) against the reference's: exp(-angle^2 / std^2)."""
  cmd = env.command_manager.get_term(command_name)
  rp = matrix_from_quat(cmd.robot_body_quat_w)
  rt = matrix_from_quat(cmd.body_quat_w)
  a = rp[:, 0].transpose(-1, -2) @ rp[:, head_index]
  b = rt[:, 0].transpose(-1, -2) @ rt[:, head_index]
  m = a.transpose(-1, -2) @ b
  cos = ((m.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
  return torch.exp(-torch.acos(cos) ** 2 / std**2)


def _pair_from_env(name: str, default: tuple[float, float]) -> tuple[float, float]:
  v = os.environ.get(name, "")
  if not v:
    return default
  a, b = (float(x) for x in v.split(","))
  return a, b


def xgoduck_heavy_real_v6_song_plant_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """V5Song + planted feet (song v3, motion v5 pins both foot sites): foot-slip and foot-height kernels on the ankle
  bodies in the world-model reward and in the sim reward. SM_FOOT_SLIP="weight,std" (default 1.0,0.04 m/s),
  SM_FOOT_Z="weight,std" (default 1.0,0.004 m), SM_HEAD_TRACK="weight,std" (head pose relative to the trunk, jaw_soft,
  default off)."""
  cfg = xgoduck_heavy_real_v5_song_gencoord_env_cfg(play=play)
  ws, ss = _pair_from_env("SM_FOOT_SLIP", (1.0, 0.04))
  wz, sz = _pair_from_env("SM_FOOT_Z", (1.0, 0.004))
  wh, sh = _pair_from_env("SM_HEAD_TRACK", (0.0, 0.15))
  rc = replace(XGODUCK_REAL_V5_SONG_REWARD_CFG, foot_body_indices=(3, 6), foot_z_weight=wz, foot_z_std=sz,
               foot_slip_weight=ws, foot_slip_std=ss, head_body_index=8 if wh > 0 else -1, head_weight=wh, head_std=sh)
  if wh > 0:
    cfg.rewards["motion_head_rel_ori"] = RewardTermCfg(
      func=motion_head_rel_ori_reward, weight=wh, params={"command_name": "motion", "std": sh, "head_index": 8},
    )
  cfg.rewards["motion_foot_z"] = RewardTermCfg(
    func=motion_foot_z_reward, weight=wz, params={"command_name": "motion", "std": sz, "foot_indices": (3, 6)},
  )
  cfg.rewards["motion_foot_slip"] = RewardTermCfg(
    func=motion_foot_slip_reward, weight=ws, params={"command_name": "motion", "std": ss, "foot_indices": (3, 6)},
  )
  cfg._sm_reward_cfg = rc
  return cfg


# ---------------------------------------------------------------------------------------------------------
# Song v4 (full song): pushes and drags, held actuation lags, relaxed foot slip / root position.
# ---------------------------------------------------------------------------------------------------------
def _f_env(name: str, default: float) -> float:
  v = os.environ.get(name, "")
  return float(v) if v else default


class SongPushDrag:
  """Random pushes (short impulses) and drags (sustained forces) on the trunk and on the head, plus trunk torques.

  Two independent streams per env (trunk_base, jaw_soft), each cooldown -> active -> expire. A new event is an impulse
  with probability p_impulse (|F| impulse_n, duration impulse_s) or else a drag (|F| drag_n, duration drag_s);
  horizontal direction uniform, vertical component U(-vz, vz) |F|; trunk events also carry a torque U(-1, 1) x
  tau_max per axis with probability p_tau. World-frame wrench in xfrc_applied (at the body CoM). env._ext_wrench =
  [trunk F(3), trunk tau(3), head F(3)] (world) feeds the world model's sim_ctx (ExtWrenchSpec). After an entry reset
  (SongStartMotionCommand sets env._song_entry_flag: walk-model hand-back / dance resume states) the next trunk and
  head events start within entry_s with probability entry_p. All magnitudes x SM_PUSH_SCALE. Use with mode="step".
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self._env = env
    asset: Entity = env.scene["robot"]
    names = list(asset.body_names)
    loc = [next(i for i, n in enumerate(names) if n == b or n.endswith("/" + b)) for b in ("trunk_base", "jaw_soft")]
    self._gid = [int(asset.indexing.body_ids[i].item()) for i in loc]
    self.n, self.dev, self.dt = env.num_envs, env.device, env.step_dt
    sc = float(p.get("scale", 1.0))
    self.imp_n = [tuple(x * sc for x in p["trunk_impulse_n"]), tuple(x * sc for x in p["head_impulse_n"])]
    self.drag_n = [tuple(x * sc for x in p["trunk_drag_n"]), tuple(x * sc for x in p["head_drag_n"])]
    self.cool_s = [tuple(p["trunk_cooldown_s"]), tuple(p["head_cooldown_s"])]
    self.imp_s, self.drag_s = tuple(p["impulse_s"]), tuple(p["drag_s"])
    self.p_imp, self.vz, self.p_tau = float(p["p_impulse"]), float(p["vz"]), float(p["p_tau"])
    self.tau_max = torch.tensor(p["tau_max"], device=self.dev) * sc
    self.entry_p, self.entry_s = float(p["entry_p"]), tuple(p["entry_s"])
    self.cool = torch.stack([self._u(self.n, *c) for c in self.cool_s], -1)  # (N, 2)
    self.left = torch.zeros(self.n, 2, device=self.dev)
    self.F = torch.zeros(self.n, 2, 3, device=self.dev)
    self.tau = torch.zeros(self.n, 3, device=self.dev)
    env._ext_wrench = torch.zeros(self.n, 9, device=self.dev)
    env._song_entry_flag = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

  def _u(self, n, lo, hi):
    return torch.rand(n, device=self.dev) * (hi - lo) + lo

  def __call__(self, env: ManagerBasedRlEnv, env_ids, **_) -> None:
    dt = self.dt
    was = self.left > 0
    self.left = torch.where(was, self.left - dt, self.left)
    done = was & (self.left <= 0)
    self.F = torch.where(done.unsqueeze(-1), torch.zeros_like(self.F), self.F)
    self.tau = torch.where(done[:, 0:1], torch.zeros_like(self.tau), self.tau)
    for s in range(2):
      self.cool[:, s] = torch.where(done[:, s], self._u(self.n, *self.cool_s[s]), self.cool[:, s])
    active = self.left > 0
    self.cool = torch.where(active, self.cool, self.cool - dt)
    flag = env._song_entry_flag
    if bool(flag.any()):
      hit = flag & (torch.rand(self.n, device=self.dev) < self.entry_p)
      for s in range(2):
        self.cool[:, s] = torch.where(hit & ~active[:, s], self._u(self.n, *self.entry_s), self.cool[:, s])
      flag.zero_()
    trig = (~active) & (self.cool <= 0)
    if bool(trig.any()):
      for s in range(2):
        t = trig[:, s]
        if not bool(t.any()):
          continue
        imp = torch.rand(self.n, device=self.dev) < self.p_imp
        mag = torch.where(imp, self._u(self.n, *self.imp_n[s]), self._u(self.n, *self.drag_n[s]))
        ang = torch.rand(self.n, device=self.dev) * (2 * math.pi)
        vz = (torch.rand(self.n, device=self.dev) * 2 - 1) * self.vz
        f = torch.stack([torch.cos(ang), torch.sin(ang), vz], -1) * mag.unsqueeze(-1)
        dur = torch.where(imp, self._u(self.n, *self.imp_s), self._u(self.n, *self.drag_s))
        self.F[:, s] = torch.where(t.unsqueeze(-1), f, self.F[:, s])
        self.left[:, s] = torch.where(t, dur, self.left[:, s])
        if s == 0:
          use = t & (torch.rand(self.n, device=self.dev) < self.p_tau)
          tau = (torch.rand(self.n, 3, device=self.dev) * 2 - 1) * self.tau_max
          self.tau = torch.where(use.unsqueeze(-1), tau, torch.where(t.unsqueeze(-1), torch.zeros_like(self.tau), self.tau))
    self._write(env)

  def _write(self, env) -> None:
    xf = env.sim.data.xfrc_applied
    xf[:, self._gid[0], 0:3] = self.F[:, 0]
    xf[:, self._gid[0], 3:6] = self.tau
    xf[:, self._gid[1], 0:3] = self.F[:, 1]
    env._ext_wrench = torch.cat([self.F[:, 0], self.tau, self.F[:, 1]], -1)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.left[env_ids] = 0.0
    self.F[env_ids] = 0.0
    self.tau[env_ids] = 0.0
    k = self.left[env_ids].shape[0]
    self.cool[env_ids] = torch.stack([self._u(k, 0.3, c[1]) for c in self.cool_s], -1)
    self._write(self._env)


def song_push_params() -> dict:
  """SongPushDrag parameters (SM_PUSH_SCALE scales every magnitude; SM_PUSH_ENTRY_P the post-entry probability)."""
  return dict(
    scale=_f_env("SM_PUSH_SCALE", 1.0),
    trunk_impulse_n=(1.0, 3.5), head_impulse_n=(0.4, 1.8), impulse_s=(0.04, 0.15),
    trunk_drag_n=(0.2, 1.0), head_drag_n=(0.1, 0.5), drag_s=(0.3, 2.0),
    trunk_cooldown_s=tuple(x * _f_env("SM_PUSH_COOL_SCALE", 1.0) for x in (1.5, 4.0)),
    head_cooldown_s=tuple(x * _f_env("SM_PUSH_COOL_SCALE", 1.0) for x in (2.5, 6.0)),
    p_impulse=0.5, vz=0.25, p_tau=0.3, tau_max=(0.03, 0.03, 0.05),
    entry_p=_f_env("SM_PUSH_ENTRY_P", 0.6), entry_s=(0.05, 1.2),
  )


def xgoduck_heavy_real_v7_song_push_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """V6SongPlant + song v4 hardening: random trunk / head pushes and drags and trunk torques (SongPushDrag, exposed to
  the world model as sim_ctx 'ext_wrench'), stronger root velocity kicks (SM_PUSH_VEL_SCALE x the V6 range, default 1.5), actuation
  lags held for ~1 s instead of resampled every physics step (SM_DELAY_LAGS='lo,hi' physics steps, default 4,11 =
  20-55 ms; SM_DELAY_PERIOD steps between lag draws, SM_DELAY_HOLD), relaxed root position / orientation tracking
  (SM_ROOT_STD='pos,ori', default 0.20 m, 0.60 rad: drift does not matter, so a pushed duck need not walk back) and
  foot slip default 0.5 / 0.06 m/s (SM_FOOT_SLIP)."""
  cfg = xgoduck_heavy_real_v6_song_plant_gencoord_env_cfg(play=play)
  ws, ss = _pair_from_env("SM_FOOT_SLIP", (0.5, 0.06))
  cfg.rewards["motion_foot_slip"].weight = ws
  cfg.rewards["motion_foot_slip"].params["std"] = ss
  act = cfg.scene.entities["robot"].articulation.actuators[0]
  lo, hi = (int(v) for v in os.environ.get("SM_DELAY_LAGS", "4,11").split(","))
  cfg.scene.entities["robot"].articulation.actuators = (
    replace(act, delay_min_lag=9 if play else lo, delay_max_lag=9 if play else hi,
            delay_update_period=0 if play else int(_f_env("SM_DELAY_PERIOD", 50)),
            delay_hold_prob=0.0 if play else _f_env("SM_DELAY_HOLD", 0.75)),
  )
  if not play:
    cfg.events["song_push"] = EventTermCfg(func=SongPushDrag, mode="step", params=song_push_params())
    if "push_robot" in cfg.events:
      k = _f_env("SM_PUSH_VEL_SCALE", 1.5)
      vr = cfg.events["push_robot"].params["velocity_range"]
      cfg.events["push_robot"].params["velocity_range"] = {a: (lo_ * k, hi_ * k) for a, (lo_, hi_) in vr.items()}
  rp, ro = _pair_from_env("SM_ROOT_STD", (0.20, 0.60))
  rc = replace(cfg._sm_reward_cfg, root_pos_std=rp, root_ori_std=ro, foot_slip_weight=ws, foot_slip_std=ss)
  cfg.rewards["motion_global_root_pos"].params["std"] = rp
  cfg.rewards["motion_global_root_ori"].params["std"] = ro
  cfg._sm_reward_cfg = rc
  return cfg


# ---------------------------------------------------------------------------------------------------------
# Song v5 (full song): wider IMU calibration bias (+-7-9 deg), forward CoM / head, sticky knees, and
# a forward-lean excess penalty on the trunk and the head.
# ---------------------------------------------------------------------------------------------------------
def _triple_env(name: str, default: tuple[float, ...]) -> tuple[float, ...]:
  v = os.environ.get(name, "")
  return tuple(float(x) for x in v.split(",")) if v else default


def motion_forward_excess_penalty(
  env: ManagerBasedRlEnv, command_name: str = "motion", head_index: int = 8, margin_trunk: float = 0.06,
  margin_head: float = 0.10,
) -> torch.Tensor:
  """relu(p - p_ref - margin)^2 summed over the trunk (nose-down pitch of its x axis) and the head (-z axis of
  jaw_soft), world frame (yaw-free). Use with a negative weight."""
  cmd = env.command_manager.get_term(command_name)
  rp = matrix_from_quat(cmd.robot_body_quat_w)
  rt = matrix_from_quat(cmd.body_quat_w)
  pt = torch.asin((-rp[:, 0, 2, 0]).clamp(-1.0, 1.0)); pt_ref = torch.asin((-rt[:, 0, 2, 0]).clamp(-1.0, 1.0))
  ph = torch.asin(rp[:, head_index, 2, 2].clamp(-1.0, 1.0)); ph_ref = torch.asin(rt[:, head_index, 2, 2].clamp(-1.0, 1.0))
  return (pt - pt_ref - margin_trunk).clamp(min=0.0) ** 2 + (ph - ph_ref - margin_head).clamp(min=0.0) ** 2


def randomize_bam_friction_knee(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  scale_range: tuple[float, float] = (0.9, 1.1),
  per_joint: bool = True,
  knee_range: tuple[float, float] | None = None,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """randomize_bam_friction + an own range for the knee joints (song v5: the real knees are ~x2.8 stickier)."""
  randomize_bam_friction(env, env_ids, scale_range=scale_range, per_joint=per_joint, asset_cfg=asset_cfg)
  if knee_range is None:
    return
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)
  asset: Entity = env.scene[asset_cfg.name]
  lo, hi = knee_range
  for act in asset.actuators:
    if isinstance(act, FrictionDRBamActuator) and act.friction_scale.shape[1] > 1:
      names = list(getattr(act, "_target_names", []))
      cols = [i for i, n in enumerate(names) if n.split("/")[-1].endswith("knee")]
      for c in cols:
        act.friction_scale[env_ids, c] = torch.rand(len(env_ids), device=env.device) * (hi - lo) + lo


def randomize_neck_kp(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kp_range: tuple[float, float] = (0.5, 1.1),
  joint_suffixes: tuple[str, ...] = ("neck_pitch", "head_pitch"),
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Per-episode firmware kp scale of the neck / head-pitch servos (song v5: the stance neck sag of five robot captures
  fits a neck kp x0.6 with the nominal head). Expands the actuator's per-env kp_scale (N, 1) to per joint (N, J) once."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.long)
  asset: Entity = env.scene[asset_cfg.name]
  lo, hi = kp_range
  for act in asset.actuators:
    ks = getattr(act, "kp_scale", None)
    if ks is None:
      continue
    names = [n.split("/")[-1] for n in getattr(act, "_target_names", [])]
    if ks.shape[1] == 1 and len(names) > 1:
      act.kp_scale = ks.expand(-1, len(names)).clone()
      act.default_kp_scale = act.default_kp_scale.expand(-1, len(names)).clone()
    cols = [i for i, n in enumerate(names) if n in joint_suffixes]
    for c in cols:
      act.kp_scale[env_ids, c] = torch.rand(len(env_ids), device=env.device) * (hi - lo) + lo


def xgoduck_heavy_real_v8_song_robust_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """V7SongPush + song v5 robustness: trunk CoM x DR SM_COM_X='lo,hi' (default -0.010,0.022 m), head payload mass
  SM_HEAD_MASS (default 0.010,0.090 kg) and CoM offset along its local z SM_HEAD_COM_Z (default -0.030,0.012 m; -z =
  forward, sim_ctx 'head_com'), per-joint BAM friction SM_BAM_FRIC (default 0.75,2.2), neck torque SM_NECK_TORQUE
  (default -0.12,0.20 N m), forward-lean excess penalty SM_FWD_PEN='weight,margin_trunk,margin_head' (default
  30,0.06,0.10 rad; world model + sim reward). IMU bias via SM_IMU_BIAS (obs_delay) as before (launch: 8,5)."""
  cfg = xgoduck_heavy_real_v7_song_push_gencoord_env_cfg(play=play)
  if not play:
    cx = _pair_from_env("SM_COM_X", (-0.010, 0.022))
    cfg.events["base_com"].params["ranges"] = {0: cx, 1: (-0.007, 0.007), 2: (-0.008, 0.008)}
    cfg.events["payload_head_mass"].params["ranges"] = _pair_from_env("SM_HEAD_MASS", (0.010, 0.090))
    hz = _pair_from_env("SM_HEAD_COM_Z", (-0.030, 0.012))
    cfg.events["head_com"] = EventTermCfg(
      mode="startup", func=dr.body_com_offset,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("payload_head",)), "operation": "add",
              "ranges": {0: (0.0, 0.0), 1: (0.0, 0.0), 2: hz}},
    )
    cfg.events["bam_friction"].params["scale_range"] = _pair_from_env("SM_BAM_FRIC", (0.75, 2.2))
    cfg.events["bam_friction"].params["per_joint"] = True
    if os.environ.get("SM_KNEE_FRIC"):
      cfg.events["bam_friction"].func = randomize_bam_friction_knee
      cfg.events["bam_friction"].params["knee_range"] = _pair_from_env("SM_KNEE_FRIC", (1.0, 3.4))
    cfg.events["neck_torque"].params["torque_range"] = _pair_from_env("SM_NECK_TORQUE", (-0.12, 0.20))
    if os.environ.get("SM_NECK_KP"):
      cfg.events["neck_kp"] = EventTermCfg(func=randomize_neck_kp, mode="reset",
                                           params={"kp_range": _pair_from_env("SM_NECK_KP", (0.5, 1.1)), "asset_cfg": SceneEntityCfg("robot")})
  w, mt, mh = _triple_env("SM_FWD_PEN", (30.0, 0.06, 0.10))
  if w > 0:
    cfg.rewards["motion_forward_excess"] = RewardTermCfg(
      func=motion_forward_excess_penalty, weight=-w,
      params={"command_name": "motion", "head_index": 8, "margin_trunk": mt, "margin_head": mh},
    )
  cfg._sm_reward_cfg = replace(cfg._sm_reward_cfg, fwd_weight=w, fwd_head_index=8, fwd_margin_trunk=mt, fwd_margin_head=mh)
  return cfg


# ---------------------------------------------------------------------------------------------------------
# Song v6 (full song safety): asymmetric weak / sticky right knee (kp, friction, backlash), low supply voltage with load sag,
# control-loop gaps (runner + world model, SM_LOOP_GAP), an unplanned-foot-lift penalty, command-outlier penalties and
# (by launch env) fewer pushes.
# ---------------------------------------------------------------------------------------------------------
def randomize_song_v6_servos(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  scale_range: tuple[float, float] = (0.75, 2.2),
  per_joint: bool = True,
  knee_range: tuple[float, float] | None = (1.0, 3.4),
  rk_kp_range: tuple[float, float] = (0.5, 1.0),
  rk_kp_p: float = 0.75,
  rk_fric_range: tuple[float, float] = (1.0, 3.0),
  neck_kp_range: tuple[float, float] | None = None,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Per-episode servo DR: randomize_bam_friction_knee (all joints + both knees), then the RIGHT knee only: firmware kp
  x U(rk_kp_range) with probability rk_kp_p (else x1) and friction x U(rk_fric_range) on top; optional neck / head-pitch
  kp x U(neck_kp_range). kp_scale is expanded to per joint (N, J) once."""
  randomize_bam_friction_knee(env, env_ids, scale_range=scale_range, per_joint=per_joint, knee_range=knee_range,
                              asset_cfg=asset_cfg)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.long)
  n = len(env_ids)
  asset: Entity = env.scene[asset_cfg.name]
  for act in asset.actuators:
    ks = getattr(act, "kp_scale", None)
    if ks is None:
      continue
    names = [nm.split("/")[-1] for nm in getattr(act, "_target_names", [])]
    if "right_knee" not in names:
      continue
    if ks.shape[1] == 1 and len(names) > 1:
      act.kp_scale = ks.expand(-1, len(names)).clone()
      act.default_kp_scale = act.default_kp_scale.expand(-1, len(names)).clone()
    rk = names.index("right_knee")
    lo, hi = rk_kp_range
    weak = torch.rand(n, device=env.device) < rk_kp_p
    kp = torch.where(weak, torch.rand(n, device=env.device) * (hi - lo) + lo, torch.ones(n, device=env.device))
    act.kp_scale[env_ids, rk] = kp
    fs = getattr(act, "friction_scale", None)
    if fs is not None and fs.shape[1] > 1:
      flo, fhi = rk_fric_range
      act.friction_scale[env_ids, rk] = fs[env_ids, rk] * (torch.rand(n, device=env.device) * (fhi - flo) + flo)
    if neck_kp_range is not None:
      nlo, nhi = neck_kp_range
      for c in [i for i, nm in enumerate(names) if nm in ("neck_pitch", "head_pitch")]:
        act.kp_scale[env_ids, c] = torch.rand(n, device=env.device) * (nhi - nlo) + nlo
    env._song_v6_servo = (act, rk, names.index("neck_pitch") if "neck_pitch" in names else rk)


def motion_foot_lift_penalty(
  env: ManagerBasedRlEnv, command_name: str = "motion", margin: float = 0.004, scale: float = 0.01,
  foot_indices: tuple[int, ...] = (3, 6),
) -> torch.Tensor:
  """sum_f relu(z_f - z_ref_f - margin) / scale on the ankle bodies (unplanned lifts / steps). Negative weight."""
  cmd = env.command_manager.get_term(command_name)
  dz = cmd.robot_body_pos_w[:, list(foot_indices), 2] - cmd.body_pos_w[:, list(foot_indices), 2]
  return (dz - margin).clamp(min=0.0).sum(-1) / scale


def command_outlier_penalty(env: ManagerBasedRlEnv, margin: float = 0.35, action_name: str = "joint_pos") -> torch.Tensor:
  """sum_j relu(|q_target_j - q_j| - margin)^2 over the servo targets. Negative weight."""
  term = env.action_manager.get_term(action_name)
  q = env.scene["robot"].data.joint_pos[:, term.target_ids]
  return ((term._processed_actions - q).abs() - margin).clamp(min=0.0).pow(2).sum(-1)


def xgoduck_heavy_real_v9_song_safe_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """V8SongRobust + song v6 (see the section comment). Env knobs: SM_VIN='lo,hi' (default 6.6,7.9 V), SM_VIN_DROP
  (0.0,0.7 V/Nm load sag), SM_VIN_MIN (6.0), SM_KNEE_FRIC (1.0,3.4 both knees), SM_RK_KP (0.5,1.0), SM_RK_KP_P (0.75),
  SM_RK_FRIC (1.0,3.0), SM_RK_BACKLASH='lo,hi' half-width rad (0.026,0.061 = 1.5-3.5 deg), SM_NECK_KP (off),
  SM_LIFT_PEN='weight,margin' (1.0,0.004), SM_CMD_PEN='weight,margin' (2.0,0.35), SM_CMD_LIMIT_PEN (2.0)."""
  cfg = xgoduck_heavy_real_v8_song_robust_gencoord_env_cfg(play=play)
  if not play:
    act = cfg.scene.entities["robot"].articulation.actuators[0]
    cfg.scene.entities["robot"].articulation.actuators = (
      replace(act, vin_range=_pair_from_env("SM_VIN", (6.6, 7.9)), vin_drop_gain_range=_pair_from_env("SM_VIN_DROP", (0.0, 0.7)),
              vin_min=_f_env("SM_VIN_MIN", 6.0)),
    )
    ev = cfg.events["bam_friction"]
    ev.func = randomize_song_v6_servos
    ev.params["knee_range"] = _pair_from_env("SM_KNEE_FRIC", (1.0, 3.4))
    ev.params["rk_kp_range"] = _pair_from_env("SM_RK_KP", (0.5, 1.0))
    ev.params["rk_kp_p"] = _f_env("SM_RK_KP_P", 0.75)
    ev.params["rk_fric_range"] = _pair_from_env("SM_RK_FRIC", (1.0, 3.0))
    ev.params["neck_kp_range"] = _pair_from_env("SM_NECK_KP", (1.0, 1.0)) if os.environ.get("SM_NECK_KP") else None
    cfg.events.pop("neck_kp", None)
    if os.environ.get("SM_BACKLASH_ALL"):  # gear play of every servo, one value per env (startup; before rk_backlash)
      alo, ahi = _pair_from_env("SM_BACKLASH_ALL", (0.0262, 0.0611))
      cfg.events["backlash_all"] = EventTermCfg(
        func=dr.joint_limits, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^passive_.*_backlash$",)), "operation": "abs",
                "ranges": {0: (-ahi, -alo), 1: (alo, ahi)}, "shared_random": True},
      )
    blo, bhi = _pair_from_env("SM_RK_BACKLASH", (0.0262, 0.0611))
    cfg.events["rk_backlash"] = EventTermCfg(
      func=dr.joint_limits, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=("passive_right_knee_backlash",)), "operation": "abs",
              "ranges": {0: (-bhi, -blo), 1: (blo, bhi)}},
    )
  lw, lm = _pair_from_env("SM_LIFT_PEN", (1.0, 0.004))
  cw, cm = _pair_from_env("SM_CMD_PEN", (2.0, 0.35))
  clw = _f_env("SM_CMD_LIMIT_PEN", 2.0)
  if lw > 0:
    cfg.rewards["motion_foot_lift"] = RewardTermCfg(
      func=motion_foot_lift_penalty, weight=-lw, params={"command_name": "motion", "margin": lm, "foot_indices": (3, 6)})
  if cw > 0:
    cfg.rewards["command_outlier"] = RewardTermCfg(func=command_outlier_penalty, weight=-cw, params={"margin": cm})
  cfg._sm_reward_cfg = replace(cfg._sm_reward_cfg, foot_body_indices=(3, 6), lift_weight=lw, lift_margin=lm,
                               cmd_weight=cw, cmd_margin=cm, cmd_limit_weight=clw)
  return cfg
