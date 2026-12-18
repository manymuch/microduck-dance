"""SuperMimic GenCoord task for Pollen MicroDuck (737g+, Dynamixel XL330 BAM, ±1° backlash)."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

import mjlab.envs.mdp as mdp
import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from supermimic.tasks.env_cfgs import (
  _goal_obs_group,
  joint_pos,
  joint_vel,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)
from supermimic.tasks.xgoduck_heavy import (
  XGODUCK_COLLISION,
  XGODUCK_REWARD_CFG,
  XGODUCK_TRACKED_BODIES,
  BacklashEncoderBamActuatorCfg,
  expand_bam_friction_fields,
  randomize_bam_friction,
  xgoduck_encoder_joint_pos_rel,
  xgoduck_servo_joint_vel,
)

_WS_ROOT = Path(__file__).resolve().parents[4]
_MICRODUCK_DIR = Path(
  os.environ.get("MICRODUCK_ASSETS_DIR", str(_WS_ROOT / "assets/microduck"))
)
MICRODUCK_WALK_BACKLASH_XML = _MICRODUCK_DIR / "robot_walk_backlash.xml"
_XL330_JSON = _MICRODUCK_DIR / "params/xl330/m6.json"

MICRODUCK_STAND_Z = 0.1200

MICRODUCK_HOME_JOINT_POS = {
  r"^passive_.*_backlash$": 0.0,
  r"^(?!passive_).*hip_yaw.*": 0.0,
  r"^(?!passive_).*left_hip_roll.*": -0.0873,
  r"^(?!passive_).*right_hip_roll.*": 0.0873,
  r"^(?!passive_).*left_hip_pitch.*": -0.4579,
  r"^(?!passive_).*right_hip_pitch.*": 0.4579,
  r"^(?!passive_).*left_knee.*": -0.0049,
  r"^(?!passive_).*right_knee.*": 0.0049,
  r"^(?!passive_).*left_ankle.*": 0.4530,
  r"^(?!passive_).*right_ankle.*": -0.4530,
  r"^(?!passive_).*neck_pitch.*": 0.3491,
  r"^(?!passive_).*head_pitch.*": 0.3491,
  r"^(?!passive_).*head_yaw.*": 0.0,
  r"^(?!passive_).*head_roll.*": 0.0,
}


def _get_microduck_walk_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(MICRODUCK_WALK_BACKLASH_XML))
  for geom in spec.geoms:
    if not geom.name:
      geom.contype = 0
      geom.conaffinity = 0
  return spec


def make_microduck_backlash_robot_cfg(play: bool = False) -> EntityCfg:
  act_cfg = BacklashEncoderBamActuatorCfg(
    json_path=str(_XL330_JSON),
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=200.0,
    vin_range=(7.4, 7.4) if play else (6.5, 8.2),
    vin_drop_gain_range=(0.0, 0.0) if play else (0.0, 0.2),
    vin_min=6.0,
    delay_min_lag=3,
    delay_max_lag=3 if play else 6,
  )
  return EntityCfg(
    spec_fn=_get_microduck_walk_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, MICRODUCK_STAND_Z),
      joint_pos=deepcopy(MICRODUCK_HOME_JOINT_POS),
      joint_vel={".*": 0.0},
    ),
    collisions=(XGODUCK_COLLISION,),
    articulation=EntityArticulationInfoCfg(
      actuators=(act_cfg,),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


def microduck_backlash_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """SuperMimic GenCoord environment for Pollen MicroDuck (XL330 BAM + ±1° backlash)."""
  cfg = make_tracking_env_cfg()
  cfg.sim.mujoco.timestep = 0.005
  cfg.sim.mujoco.iterations = 20
  cfg.sim.mujoco.ls_iterations = 30
  cfg.decimation = 4
  cfg.scene.entities = {"robot": make_microduck_backlash_robot_cfg(play=play)}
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
    kept_events["trunk_mass_scale"] = EventTermCfg(
      func=dr.body_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        "operation": "scale",
        "ranges": (0.92, 1.25),  # spans 720g -> 798g real-world MicroDuck builds
      },
    )
  cfg.events = kept_events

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

  cfg._sm_reward_cfg = XGODUCK_REWARD_CFG

  cfg.terminations.pop("ee_body_pos", None)
  cfg.terminations["anchor_pos"].params["threshold"] = 0.050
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
