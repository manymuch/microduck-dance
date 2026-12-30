# AGENTS.md — AI Agent Playbook for `microduck-dance`

You are an AI coding agent helping a user choreograph, train, validate, and safely deploy a song-locked dance on **Pollen MicroDuck** (`microduck`) or **XGO Duck 870 g** (`xgoduck_870g`) using **SOMA Retargeter → SuperMimic Differentiable World-Model RL → 50 Hz ONNX**.

Keep code changes minimal. Almost every song only requires editing a declarative `choreo.yaml` and running the deterministic CLI tools in `duckdance/`. Read `CHOREOGRAPHY.md` for detailed musical phrasing, move selection, physical duck constraints, and zero-retrain audio alignment (`duck-align`).

> **Y.M.C.A. on the 878 g walking-foot XGO Duck.** Start with `python examples/ymca/verify.py` and `python examples/ymca/test_session.py`. Follow [the deployment guide](examples/ymca/deploy/DEPLOY_YMCA.md) for local audio, preflight and integration. Keep the matched ensemble together. The general training instructions below apply to new dances.

---

## 0. Required User Inputs Before Starting

Confirm or infer these four inputs from the user's prompt:
1. **Robot profile:** `microduck` (Pollen MicroDuck, Dynamixel XL330, `stand_z=0.1200 m`) or `xgoduck_870g` (XGO Duck 870 g AI build, HLS1910, `stand_z=0.139158 m`).
2. **Audio file:** Local `.mp3`/`.wav`/`.flac`/`.m4a` path (or none for a zero-dataset smoke test using `tests/fixtures/smoke_groove/`).
3. **Mocap clips (optional):** Directory of SOMA `.bvh` files (or already-retargeted 50 Hz `.npz` clips). If the user has no mocap clips yet, use `clip: procedural:groove` in `choreo.yaml` for a working baseline immediately.
4. **Song highlights (optional):** Any lyrics/chant/drop timestamps the user wants accented with head shakes or nods.

---

## 1. End-to-End Agent State Machine (Stages 0–6)

Run each stage in order and verify its exit gate before advancing.

### Stage 0 — Bootstrap Workspace (Once per Machine)
```bash
bash scripts/bootstrap.sh ./workspace
```
- Clones pinned `supermimic`, `mjlab_research`, `bam`, `soma-retargeter`, fetches official MicroDuck & XGO Duck STLs into `robots/<robot>/assets/`, applies `patches/supermimic_duck.patch`, installs `supermimic_ext/*`, and runs `uv sync` + editable install of `microduck-dance`.
- **Gate:**
  ```bash
  cd workspace/supermimic
  uv run python -c "import supermimic.tasks, mujoco, onnxruntime, bam, duckdance; print('OK')"
  ```
- **Zero-dataset 2-minute smoke test** (recommended first time on a new GPU):
  ```bash
  uv run duck-smoke --robot microduck --out ../assets/motions/smoke_microduck.npz
  ROBOT=microduck MOTION_NPZ=../assets/motions/smoke_microduck.npz NUM_ENVS=256 MAX_ITERS=100 SAVE_INTERVAL=50 bash ../../scripts/train_clip.sh
  ```
  Verify stdout prints `[INFO] Restored env cfg attributes: ['_sm_reward_cfg', ...]` and writes `checkpoints/000050/policy_motion.onnx`.

### Stage 1 — Analyze Any Song Audio → `timeline.json`
```bash
mkdir -p songs/<song_slug>
uv run duck-analyze --audio /path/to/song.mp3 --out songs/<song_slug>/timeline.json
```
- Inspect `songs/<song_slug>/timeline.json`: check `tempo.bpm`, `tempo.beat0_s`, `tempo.downbeat_beat_mod4`, `bars` (energy `0.0–1.0`), and `sections`.
- If the detected BPM is half-time or double-time (e.g., 64 instead of 128), re-run with `--bpm-hint <expected_bpm>`.
- **Gate:** `timeline.json` exists, `tempo.bpm` is in `[80, 175]`, and `sections` align with the song's intro/verse/chorus/outro.

### Stage 2 — Retarget Human Mocap BVHs (Optional)
Skip this stage if using `clip: procedural:groove` or already-retargeted `.npz` clips.

1. Set up `workspace/soma-retargeter` in its own venv (`cd workspace/soma-retargeter && uv sync`).
2. Run flat-foot SOMA retargeting (inside the `soma-retargeter` venv):
   ```bash
   python /path/to/microduck-dance/duckdance/retarget.py \
     --robot <microduck|xgoduck_870g> \
     --soma-root workspace/soma-retargeter \
     --bvh-dir /path/to/bvh_clips \
     --csv-dir songs/<song_slug>/csv \
     --out-dir songs/<song_slug>/clips
   ```
   *(If `duckdance` is not installed in the SOMA venv, pass `--bvh-dir` in SOMA's venv and then run `--csv-dir` in `workspace/supermimic`'s venv to pack `.npz` files.)*
- **Gate:** Each clip `.npz` passes feasibility filtering (`max_qd_deg <= 220`, `foot_lift_max_mm` clean, 28 hinge joints in `robot_walk_backlash.xml` order).

### Stage 3 — Author Declarative `choreo.yaml` & Build 50 Hz Dance `.npz`
Read `songs/<song_slug>/timeline.json` and `CHOREOGRAPHY.md`, then write `songs/<song_slug>/choreo.yaml` (use `examples/ymca/choreo.yaml` or `tests/fixtures/smoke_groove/choreo.yaml` as a template).

**Choreography Heuristics (Follow Strictly):**
- **Match clip period to song BPM:** Choose `beats` per move cycle so `clip_period / (beats * beat_period_s)` stays within **`[0.70, 1.40]`**. Heavy time-warping (>1.5×) causes unnatural motion or speed-limiter clipping.
- **Start and end gently:** Keep `start_hold_beats: 1.0`, `start_fade_beats: 4.0`, and ease the first segment's `amp_start: 0.0 -> 0.6` and the last segment's `amp_end: 0.0`. Abrupt `t = 0` starts trigger servo startup oscillation.
- **Match move energy to bar energy:** Map `low` bars to robot/subtle groove (`amp: 0.6–0.8`), `mid` bars (verses) to hip-sway/head-accent (`amp: 0.85–1.0`), `high` bars (choruses) to energetic moves (`amp: 0.9–1.0`).
- **Beat-locked head accents:** During vocal hooks or chants, add beat lists under `accents:` with `calm_body: 0.35`, `amp_deg: 22–25`. Calming the legs while the head shakes keeps the duck balanced and makes the head cue readable.
- **Robot-specific CoM & head trim:**
  - `xgoduck_870g` (heavy AI head): keep `trunk_pitch_deg: 1.5`, `head_pitch_scale: 0.60`, `max_qd_deg: 200.0`.
  - `microduck` (lighter head, XL330): start with `trunk_pitch_deg: 0.0`, `head_pitch_scale: 0.85`, `max_qd_deg: 215.0`.

Build the 50 Hz backlash28 `.npz` and inspect its kinematics audit JSON:
```bash
uv run duck-build \
  --choreo songs/<song_slug>/choreo.yaml \
  --timeline songs/<song_slug>/timeline.json \
  --clips-dir songs/<song_slug>/clips \
  --out songs/<song_slug>/dance_backlash28.npz
```
- **Gate (inspect `dance_backlash28.json`):**
  - `max_qd_deg <= 205` (XGO Duck) or `<= 220` (MicroDuck)
  - `limiter_frac_below_0p95 < 0.15` (if higher, lower segment `amp` or increase `beats` per cycle)
  - `com_x_over_midfoot_mm` median within `[-6, +12] mm` (if `< -6 mm`, increase `trunk_pitch_deg` by `+1.0°`)
  - `foot_tilt_mismatch_deg_p95 < 8.0°`

### Stage 4 — Train SuperMimic World-Model Policy (1 GPU)
- **Short clip (<= 30 s):**
  ```bash
  ROBOT=<microduck|xgoduck_870g> \
  MOTION_NPZ="$PWD/songs/<song_slug>/dance_backlash28.npz" \
  RUN_NAME="<song_slug>_s11" \
  MAX_ITERS=6000 SAVE_INTERVAL=1000 \
  bash scripts/train_clip.sh
  ```
- **Full song (1–5 min, hardware-hardened):**
  ```bash
  ROBOT=<microduck|xgoduck_870g> \
  MOTION_NPZ="$PWD/songs/<song_slug>/dance_backlash28.npz" \
  RUN_NAME="<song_slug>_v9safe_s705" \
  MAX_ITERS=20000 SAVE_INTERVAL=2000 \
  bash scripts/train_song.sh
  ```
- **Gate:** Multiple checkpoints saved (`SM_KEEP_CKPTS=1`) under `workspace/supermimic/logs/.../checkpoints/<iter>/policy_motion.onnx`. Never pick the winner by training reward alone — evaluate the last 4–6 checkpoints in Stage 5!

### Stage 5 — Slim ONNX Export, REAL-LAT Validation & Safety Clamp
For each candidate checkpoint `<iter>`:
1. Export slim `[1, 668] -> [1, 14]` ONNX:
   ```bash
   uv run duck-export \
     --src workspace/supermimic/logs/.../checkpoints/<iter>/policy_motion.onnx \
     --out songs/<song_slug>/out/policy_<iter>.onnx \
     --motion songs/<song_slug>/dance_backlash28.npz \
     --timeline songs/<song_slug>/timeline.json \
     --robot <microduck|xgoduck_870g> \
     --song "<song_title>"
   ```
2. Validate under **realistic hardware latency, gear backlash, and rail sag** (never nominal alone!):
   ```bash
   uv run duck-validate --robot <robot> --onnx songs/<song_slug>/out/policy_<iter>.onnx \
     --motion songs/<song_slug>/dance_backlash28.npz --suite reallat \
     --out songs/<song_slug>/out/val_reallat_<iter>.json
   ```
3. Run the strict robot-fitted stress suite (`fit32`) on the top 1–2 candidates:
   ```bash
   uv run duck-validate --robot <robot> --onnx songs/<song_slug>/out/policy_<best>.onnx \
     --motion songs/<song_slug>/dance_backlash28.npz --suite fit32 \
     --out songs/<song_slug>/out/val_fit32_<best>.json
   ```
4. Generate per-joint target safety clamp (`ref ± 25° ∪ validated_envelope ± 5°`) and re-verify with `--clamp`:
   ```bash
   uv run duck-export \
     --motion songs/<song_slug>/dance_backlash28.npz \
     --clamp-out songs/<song_slug>/out/clamp_ranges.json \
     --val-json songs/<song_slug>/out/val_reallat_<best>.json songs/<song_slug>/out/val_fit32_<best>.json

   uv run duck-validate --robot <robot> --onnx songs/<song_slug>/out/policy_<best>.onnx \
     --motion songs/<song_slug>/dance_backlash28.npz --suite fit32 \
     --clamp songs/<song_slug>/out/clamp_ranges.json \
     --out songs/<song_slug>/out/val_fit32_clamped.json
   ```
- **Gate:** `reallat` survival = `100%` (8/8) and `fit32` survival >= `90%` (`>= 29/32`), median `tilt_err_deg < 4.5°`, `clamp_hits` near zero on passing runs.

### Stage 6 — Safety-Gated Real-Robot Deployment
Before commanding any real servos, confirm the user is physically next to the robot with an E-stop / catch ready:
1. Copy `policy_<best>.onnx`, `dance_backlash28.npz`, `clamp_ranges.json`, and `runtime/` onto the robot controller.
2. Run **pre-flight check** (`runtime/preflight_song.py`) while the duck stands on a flat floor: verifies IMU tilt matches leg kinematics within `±3°` (catches tilted IMU calibration), checks battery voltage and servo feedback.
3. Run a **first dry run** on a soft surface / tether and record a flight trace (`runtime/song_trace.py`).
4. Run **`runtime/trace_check.py`** on the captured trace to verify the controller's recorded servo targets match offline ONNX replay bit-for-bit (catches misconfigured action alphas, hidden rate limiters, or wrong joint sign/order).

---

## 2. Hard Invariants ("Never Violate")

1. **Always set `SM_RESTORE_CFG_ATTRS=1`** when running `supermimic/scripts/train.py`. Without it, `tyro` silently drops `_sm_reward_cfg` and BAM electrical `sim_ctx`, training with humanoid tolerances instead of duck tolerances.
2. **Never deploy a policy validated only on `nominal` (15 ms) sim.** Real duck loops have 35–65 ms actuation lag, 20 ms obs lag, and ±1.5–3.5° gear play. Require `reallat` + `fit32` pass first.
3. **Never clamp `prev_action` in the 668D observation.** The safety clamp (`clamp_ranges.json`) clamps only the servo degree targets sent to hardware; `obs[34:48]` MUST always receive the unclamped raw ONNX output from the previous tick.
4. **Always instantiate BAM `MujocoController` BEFORE setting `data.qpos`** in any custom MuJoCo validation script (`MujocoController.__init__` zeroes servo `qpos`).
5. **Never skip `preflight_song.py` or `trace_check.py`** when deploying to real hardware.

---

## 3. Exact 668D Runtime I/O Contract (`song_motion_window_v1`)

- **Input:** `obs` (`float32`, `[1, 668]`)
  - `[0:3]` `projected_gravity` (body-frame unit gravity, `[0, 0, -1]` upright)
  - `[3:6]` `base_ang_vel` (body-frame gyro, rad/s)
  - `[6:20]` `q - home` (14 active joints, rad, policy order)
  - `[20:34]` `qd` (14 active joint velocities, rad/s, policy order)
  - `[34:48]` `prev_action` (previous **raw** ONNX output, before EMA and before clamp)
  - `[48:608]` 10 future goal frames `k + 5*i` (`i = 0..9`, clamped to `T-1`), each `[joint_pos28, joint_vel28]` (56D × 10 = 560D)
  - `[608:668]` 10 future relative trunk orientations `rot6d(R_robot^T @ R_ref)` row-major first two columns (6D × 10 = 60D), with `R_robot` yaw estimated by the leaky gyro-z integrator (`YAW_TAU_S = 10 s`, clamped to `±30°`)
- **Output:** `actions` (`float32`, `[1, 14]`), policy joint order:
  `[left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle, neck_pitch, head_pitch, head_yaw, head_roll, right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle]`
- **Control law at 50 Hz:** `act_filt = alpha * act_filt + (1 - alpha) * raw_action` (`alpha = 0.15`), then `target_rad = home_rad + act_filt`, convert to motor degrees and apply `clamp_ranges.json`.

---

## 4. Troubleshooting Decision Table

| Symptom | Root Cause | Action / Knob |
|---|---|---|
| 5–6 Hz leg chatter or sudden fall in `reallat`/`fit32` | Actuation/obs delay too narrow during training | Train with `SM_OBS_DELAY=1`, `SM_DELAY_LAGS="4,13"`, `SM_DELAY_PERIOD=200`, `SM_DELAY_HOLD=200`, `SM_BACKLASH_ALL="0.0262,0.0611"` |
| Duck tips backward repeatedly (`fall_dir: pitch_back`) | Heavy head / CoM behind mid-foot | Raise `trunk_pitch_deg` by `+1.0°` to `+1.5°` in `choreo.yaml` and rebuild `.npz`; verify `com_x_over_midfoot_mm` median > `0 mm` |
| Falls right at start (`t < 2 s`) | Abrupt start or IMU calibration tilt | Keep `start_hold_beats: 1.0`, `start_fade_beats: 4.0`, train with `SM_IMU_BIAS="8,5"`, run `preflight_song.py` on flat floor |
| Head nods / chant shakes look weak in sim | 9-body average ori reward dilutes head error | Increase `SM_HEAD_TRACK="1.5,0.20"` (or `"2.0,0.18"`) |
| Unplanned foot lifts / sliding (`foot_lift_ticks` high) | Foot slip/height reward too weak | Keep `SM_FOOT_Z="1.0,0.004"`, `SM_FOOT_SLIP="1.0,0.04"`, `SM_LIFT_PEN="1.0,0.004"` |
| Wild single-tick knee spike (`clamp_hits > 0`) | Unpenalized action outlier | Keep `SM_CMD_PEN="2.0,0.35"`, `SM_CMD_LIMIT_PEN="2.0"`, and always deploy with `clamp_ranges.json` |
| Real robot falls despite passing `fit32` | Controller mismatch (extra rate limiter, wrong alpha, tilted IMU) | Capture trace and run `runtime/trace_check.py` + `runtime/preflight_song.py` |
