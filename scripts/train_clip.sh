#!/usr/bin/env bash
# Train a single-clip SuperMimic dance policy on 1 GPU (Pollen MicroDuck or XGO Duck 870g).
#
# Usage:
#   ROBOT=microduck MOTION_NPZ=/path/to/clip_backlash28.npz bash scripts/train_clip.sh
#   ROBOT=xgoduck_870g MOTION_NPZ=/path/to/clip_backlash28.npz bash scripts/train_clip.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_ROOT="${WS_ROOT:-$REPO_DIR/workspace}"
ROBOT="${ROBOT:-microduck}"
if [ "$ROBOT" = "microduck" ]; then
  DEFAULT_TASK="SuperMimic-GenCoord-MicroDuck"
else
  DEFAULT_TASK="SuperMimic-GenCoord-XgoDuckHeavyRealV4Lat"
fi
TASK="${TASK:-$DEFAULT_TASK}"
MOTION_NPZ="${MOTION_NPZ:?Set MOTION_NPZ to a 50 Hz backlash28 .npz file}"
RUN_NAME="${RUN_NAME:-${ROBOT}_clip_s11}"
SEED="${SEED:-11}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITERS="${MAX_ITERS:-6000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
SLOT_MOTION="${SLOT_MOTION:-1.0}"
SLOT_PHASE61="${SLOT_PHASE61:-0.0}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export MUJOCO_GL="${MUJOCO_GL:-disabled}"
export PYTHONUNBUFFERED=1
export SM_KEEP_CKPTS=1
export SM_RESTORE_CFG_ATTRS=1
export SM_OBS_DELAY="${SM_OBS_DELAY:-1}"
export SM_IMU_BIAS="${SM_IMU_BIAS:-5,3}"
export SM_DELAY_LAGS="${SM_DELAY_LAGS:-4,12}"
export SM_DELAY_PERIOD="${SM_DELAY_PERIOD:-200}"
export SM_DELAY_HOLD="${SM_DELAY_HOLD:-200}"

cd "$WS_ROOT/supermimic"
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
  --runner.slot-mix.motion "$SLOT_MOTION" \
  --runner.slot-mix.velocity 0.0 \
  --runner.slot-mix.phase61 "$SLOT_PHASE61" \
  --runner.wm.nominal-error-root-pose-pos 0.003 \
  --runner.max-iterations "$MAX_ITERS" \
  --runner.log-interval 100 \
  --runner.save-interval "$SAVE_INTERVAL"
