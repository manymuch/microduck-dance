#!/usr/bin/env bash
# Train a hardware-hardened full-song 668D SuperMimic dance policy on 1 GPU.
#
# Usage:
#   ROBOT=xgoduck_870g MOTION_NPZ=/path/to/song_backlash28.npz bash scripts/train_song.sh
#   ROBOT=microduck    MOTION_NPZ=/path/to/song_backlash28.npz bash scripts/train_song.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_ROOT="${WS_ROOT:-$REPO_DIR/workspace}"
ROBOT="${ROBOT:-xgoduck_870g}"
if [ "$ROBOT" = "microduck" ]; then
  DEFAULT_TASK="SuperMimic-GenCoord-MicroDuck"
else
  DEFAULT_TASK="SuperMimic-GenCoord-XgoDuckHeavyRealV9SongSafe"
fi
TASK="${TASK:-$DEFAULT_TASK}"
MOTION_NPZ="${MOTION_NPZ:?Set MOTION_NPZ to a 50 Hz backlash28 .npz file}"
RUN_NAME="${RUN_NAME:-${ROBOT}_song_v9safe_s705}"
SEED="${SEED:-705}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITERS="${MAX_ITERS:-20000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2000}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export MUJOCO_GL="${MUJOCO_GL:-disabled}"
export PYTHONUNBUFFERED=1
export SM_KEEP_CKPTS=1
export SM_RESTORE_CFG_ATTRS=1

if [ -n "${SM_INIT_DIR:-}" ]; then export SM_INIT_DIR; fi

export SM_OBS_DELAY="${SM_OBS_DELAY:-1}"
export SM_IMU_BIAS="${SM_IMU_BIAS:-8,5}"
export SM_DELAY_LAGS="${SM_DELAY_LAGS:-4,13}"
export SM_DELAY_PERIOD="${SM_DELAY_PERIOD:-200}"
export SM_DELAY_HOLD="${SM_DELAY_HOLD:-200}"
export SM_BACKLASH_ALL="${SM_BACKLASH_ALL:-0.0262,0.0611}"
export SM_LOOP_GAP="${SM_LOOP_GAP:-0.01,4}"

export SM_VIN="${SM_VIN:-6.6,7.9}"
export SM_VIN_DROP="${SM_VIN_DROP:-0.0,0.7}"
export SM_VIN_MIN="${SM_VIN_MIN:-6.0}"
export SM_KNEE_FRIC="${SM_KNEE_FRIC:-1.0,3.4}"
export SM_NECK_KP="${SM_NECK_KP:-0.5,1.1}"

export SM_FOOT_Z="${SM_FOOT_Z:-1.0,0.004}"
export SM_FOOT_SLIP="${SM_FOOT_SLIP:-1.0,0.04}"
export SM_HEAD_TRACK="${SM_HEAD_TRACK:-1.5,0.20}"
export SM_LIFT_PEN="${SM_LIFT_PEN:-1.0,0.004}"
export SM_CMD_PEN="${SM_CMD_PEN:-2.0,0.35}"
export SM_CMD_LIMIT_PEN="${SM_CMD_LIMIT_PEN:-2.0}"

export SM_WM_STEP_CTX="${SM_WM_STEP_CTX:-1}"
export SM_WM_PUSH_P="${SM_WM_PUSH_P:-0.3}"
export SM_PUSH_SCALE="${SM_PUSH_SCALE:-0.6}"
export SM_PUSH_COOL_SCALE="${SM_PUSH_COOL_SCALE:-2.0}"
export SM_PUSH_VEL_SCALE="${SM_PUSH_VEL_SCALE:-1.0}"
export SM_PUSH_ENTRY_P="${SM_PUSH_ENTRY_P:-0.3}"

if [ -n "${SM_SONG_ENTRIES:-}" ]; then export SM_SONG_ENTRIES; fi
if [ -n "${SM_SONG_ENTRY_P:-}" ]; then export SM_SONG_ENTRY_P; fi
if [ -n "${SM_SONG_BANK:-}" ]; then export SM_SONG_BANK; fi

cd "$WS_ROOT/supermimic"
env | grep "^SM_" | sort
uv run python -u src/supermimic/scripts/train.py \
  "$TASK" \
  --num-envs "$NUM_ENVS" \
  --env.seed "$SEED" \
  --motion-file "$MOTION_NPZ" \
  --runner.run-name "$RUN_NAME" \
  --runner.actor-obs proprio \
  --runner.history-length 1 \
  --runner.dynamics-hidden-dims "(1024,1024,1024)" \
  --runner.actor-hidden-dims "(512,256,128)" \
  --runner.latent-bc-weight 0.2 \
  --runner.slot-mix.motion 1.0 \
  --runner.slot-mix.velocity 0.0 \
  --runner.slot-mix.phase61 0.0 \
  --runner.wm.nominal-error-root-pose-pos 0.003 \
  --runner.max-iterations "$MAX_ITERS" \
  --runner.log-interval 100 \
  --runner.save-interval "$SAVE_INTERVAL"
