#!/usr/bin/env bash
# Bootstrap a clean microduck-dance SuperMimic + SOMA workspace for MicroDuck and XGO Duck.
# Usage: bash scripts/bootstrap.sh [TARGET_WS_DIR]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="${1:-$REPO_DIR/workspace}"
mkdir -p "$WS/vendor" "$WS/assets/motions"

clone_pinned() {
  local url="$1" dir="$2" rev="$3"
  if [ ! -d "$dir/.git" ]; then
    git clone "$url" "$dir"
  fi
  git -C "$dir" fetch --all --tags
  git -C "$dir" checkout "$rev"
}

echo "[1/5] Cloning pinned upstream repositories..."
clone_pinned "https://github.com/HybridRobotics/supermimic.git"     "$WS/supermimic"       "5fb9229"
clone_pinned "https://github.com/HybridRobotics/mjlab_research.git" "$WS/mjlab_research"   "379c55e"
clone_pinned "https://github.com/Rhoban/bam.git"                    "$WS/vendor/bam"       "62bd8ce"
clone_pinned "https://github.com/NVIDIA/soma-retargeter.git"        "$WS/soma-retargeter"  "cbdb2b4"

echo "[2/5] Fetching official robot STL meshes (not committed to git)..."
clone_pinned "https://github.com/pollen-robotics/microduck_rl.git"  "$WS/vendor/microduck_rl" "bae39f59"
clone_pinned "https://github.com/LuwuDynamics/xgoduck_rl.git"       "$WS/vendor/xgoduck_rl"   "fa621fc"

mkdir -p "$REPO_DIR/robots/microduck/assets" "$REPO_DIR/robots/xgoduck_870g/assets"
cp -f "$WS/vendor/microduck_rl/src/mjlab_microduck/robot/microduck/assets/"*.stl "$REPO_DIR/robots/microduck/assets/"
cp -f "$WS/vendor/xgoduck_rl/src/mjlab_microduck/robot/xgoduck/assets/"*.stl     "$REPO_DIR/robots/xgoduck_870g/assets/"

echo "[3/5] Applying SuperMimic duck patch and custom tasks..."
if git -C "$WS/supermimic" apply --check "$REPO_DIR/patches/supermimic_duck.patch" 2>/dev/null; then
  git -C "$WS/supermimic" apply "$REPO_DIR/patches/supermimic_duck.patch"
else
  echo "  Patch already applied (or workspace modified); skipping git apply."
fi
cp "$REPO_DIR/supermimic_ext/tasks/xgoduck_heavy.py"      "$WS/supermimic/src/supermimic/tasks/"
cp "$REPO_DIR/supermimic_ext/tasks/microduck_backlash.py" "$WS/supermimic/src/supermimic/tasks/"
cp "$REPO_DIR/supermimic_ext/utils/obs_delay.py"          "$WS/supermimic/src/supermimic/utils/"

echo "[4/5] Syncing robot MJCFs, meshes, and BAM actuator params into workspace..."
rm -rf "$WS/assets/microduck" "$WS/assets/xgoduck"
cp -r "$REPO_DIR/robots/microduck"    "$WS/assets/microduck"
cp -r "$REPO_DIR/robots/xgoduck_870g" "$WS/assets/xgoduck"

echo "[5/5] Installing SuperMimic + microduck-dance Python environment (uv)..."
(cd "$WS/supermimic" && uv sync && uv pip install -e "$REPO_DIR[audio]")

echo ""
echo "Workspace ready at: $WS"
echo "Quick zero-dataset smoke test:"
echo "  cd $WS/supermimic"
echo "  uv run duck-smoke --robot microduck --out $WS/assets/motions/smoke_microduck.npz"
echo "  WS_ROOT=$WS ROBOT=microduck MOTION_NPZ=$WS/assets/motions/smoke_microduck.npz NUM_ENVS=256 MAX_ITERS=100 SAVE_INTERVAL=50 bash $REPO_DIR/scripts/train_clip.sh"
