# microduck-dance

**Agent-first, minimal-code toolkit for making Pollen MicroDuck and XGO Duck dance to any song** using **SOMA Retargeter → SuperMimic Differentiable World-Model RL → 50 Hz ONNX sim-to-real**.

## Try Y.M.C.A. on XGO Duck

[Open the example](examples/ymca/) · [Integration guide](examples/ymca/deploy/DEPLOY_YMCA.md) · [Test results](examples/ymca/validation/RESULTS.md)

The included **878 g walking-foot XGO Duck** controller balances throughout the dance. It marches for 12 beats, steps forward six times and back six times, and coordinates head turns, beak movements and light cues across 14 Y-M-C-A chants.

Start with a silent CPU check from the repository root. Python 3.10+ and a Linux PC are sufficient. The check runs all seven networks without connecting to a robot.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[audio]'
python examples/ymca/verify.py
python examples/ymca/test_session.py
```

### Add your own recording

1. **Get the audio:** Download or purchase Village People's *"Y.M.C.A."* (`ymca.mp3`) from the official release links:
   - Official multi-store page: [VillagePeople.lnk.to/YMCA](https://VillagePeople.lnk.to/YMCA) ([Apple Music](https://music.apple.com/us/song/y-m-c-a/1443926626) · [Amazon Music](https://music.amazon.com/tracks/B00JNOL4I6) · [Official 1978 YouTube Video](https://www.youtube.com/watch?v=CS9OO0S5w2k))
2. **Beat-lock to the 129 BPM dance grid (zero retraining):**

```bash
duck-align \
  --audio /path/to/ymca.mp3 \
  --timeline examples/ymca/timeline.json \
  --out ymca_22k_mono.wav
```

Check that your recording matches the 3:47 arrangement. The [integration guide](examples/ymca/deploy/DEPLOY_YMCA.md) explains the audio clock, preflight, stop handling and the controller interface. The real robot completed the full body motion once without assistance. The public YMCA cues were tested offline.

<details>
<summary>Earlier hardware and simulation demonstration (870 g training profile)</summary>

![Earlier XGO Duck and simulated dance](assets/demo.gif)

</details>

## One-Line AI Agent Prompt

Drop your favorite song (e.g. `my_song.mp3`) into this repo and tell your coding agent:

> *"Follow `AGENTS.md` and `CHOREOGRAPHY.md` to choreograph, train, and REAL-LAT validate a dance for `my_song.mp3` on my `microduck` (or `xgoduck_870g`)."*

*(Both `AGENTS.md` and `CLAUDE.md` are included at the repo root.)*

---

## How It Works

```text
Any Song (.mp3/.wav)          Optional Human Mocap (.bvh)
        │                                 │
   duck-analyze                  duckdance/retarget.py
 (sub-ms BPM + bar energy)     (SOMA FlatFootConditioner)
        │                                 │
        └──────────────┬──────────────────┘
                       ▼
         AI Agent writes choreo.yaml (follows AGENTS.md)
                       │
                  duck-build
      (beat-warp, 4 Hz LPF, <=200 deg/s, CoM trim, sole grounding)
                       │
                       ▼
       SuperMimic World-Model RL on 1 GPU (scripts/train_song.sh)
      (BAM servo physics, held 20-65 ms lag, obs delay, backlash, rail sag)
                       │
                       ▼
      duck-export + duck-validate (REAL-LAT / fit32 stress suite)
      (slim [1,668]->[1,14] ONNX + per-joint safety clamp_ranges.json)
                       │
                       ▼
      50 Hz CPU Runtime (runtime/song_dance.py + preflight + trace_check)
```

---

## Supported Robots

| Profile | Robot | Servos (BAM) | Stand Z | Default SuperMimic Task |
|---|---|---|---:|---|
| `microduck` | **Pollen MicroDuck** | Dynamixel XL330 (`m6.json`) | `0.1200 m` | `SuperMimic-GenCoord-MicroDuck` |
| `xgoduck_870g` | **XGO Duck 870 g (AI build)** | HLS1910 (`1910_m6.json`) | `0.1392 m` | `SuperMimic-GenCoord-XgoDuckHeavyRealV9SongSafe` |

---

## Training smoke test with procedural motion

Prerequisites: Linux + NVIDIA GPU (CUDA 12+, 24 GB VRAM recommended for 4096 envs; 16 GB works with `NUM_ENVS=2048`), `git`, [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Clone pinned upstream repos (SuperMimic, mjlab_research, BAM, SOMA),
#    fetch official robot STL meshes, apply duck patch, and install deps:
bash scripts/bootstrap.sh ./workspace

# 2. Generate a procedural 6 s groove clip (no mocap dataset needed):
cd workspace/supermimic
uv run duck-smoke --robot microduck --out ../assets/motions/smoke_microduck.npz

# 3. Smoke-test SuperMimic world-model training (~2 min):
ROBOT=microduck \
MOTION_NPZ="$PWD/../assets/motions/smoke_microduck.npz" \
NUM_ENVS=256 MAX_ITERS=100 SAVE_INTERVAL=50 \
bash ../../scripts/train_clip.sh
```

To build a full beat-locked dance from `tests/fixtures/smoke_groove/choreo.yaml` (zero mocap required):

```bash
uv run duck-build \
  --choreo ../../tests/fixtures/smoke_groove/choreo.yaml \
  --timeline ../../tests/fixtures/smoke_groove/timeline.json \
  --out ../assets/motions/smoke_song_backlash28.npz
```

---

## Repository Layout

- `AGENTS.md` (`CLAUDE.md` symlink) — master AI-agent playbook, choreography heuristics, hard safety invariants, 668D I/O contract, and troubleshooting table
- `CHOREOGRAPHY.md` — general song-choreography guidance (energy arcs, tempo-warp rules, heavy-head CoM balance, beat-locked head accents, zero-retrain music swapping)
- `scripts/` — `bootstrap.sh`, `train_clip.sh`, `train_song.sh`
- `patches/supermimic_duck.patch` & `supermimic_ext/` — minimal duck patches & tasks on top of `HybridRobotics/supermimic` (`SM_RESTORE_CFG_ATTRS`, held latency, obs delay, IMU bias, backlash, BAM rail sag, head/foot tracking)
- `duckdance/` — minimal deterministic CLI tools:
  - `analyze_song.py` (`duck-analyze`): any audio → BPM, sub-ms beats, bar energies (`timeline.json`)
  - `align_audio.py` (`duck-align`): beat-lock any audio pressing (e.g. original *"Y.M.C.A."*) to an existing `timeline.json` without retraining
  - `retarget.py`: flat-foot SOMA BVH → 50 Hz 28-DoF backlash duck `.npz` clips
  - `smoke_groove.py` (`duck-smoke`): procedural 6 s groove generator for zero-dataset tests
  - `build_dance.py` (`duck-build`): declarative `choreo.yaml` + `timeline.json` → 50 Hz `backlash28.npz` + CoM/speed audit JSON
  - `export_onnx.py` (`duck-export`): slim `[1, 668] -> [1, 14]` ONNX extractor + `clamp_ranges.json` safety envelope builder
  - `validate.py` (`duck-validate`): self-contained CPU MuJoCo + BAM + backlash REAL-LAT / `fit32` stress suite
  - `sync_video.py` (`duck-sync`): optional band-limited GCC-PHAT phone-video-to-song audio sync
- `robots/` — `microduck/` and `xgoduck_870g/` profiles, MJCFs, and BAM servo parameter JSONs (official STLs fetched by `bootstrap.sh`)
- `runtime/` — 50 Hz CPU `onnxruntime` dance player (`song_dance.py`), IMU pre-flight check (`preflight_song.py`), and ONNX replay verifier (`trace_check.py`)
- `examples/ymca/` — the complete 878 g performance, models, cue sheet and validation results.

---

## Licensing & Upstream Credits

- Released under the **MIT License** (`LICENSE`).
- Built on top of pinned open-source projects fetched by `scripts/bootstrap.sh`:
  - [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) & [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research)
  - [Rhoban/bam](https://github.com/Rhoban/bam)
  - [NVIDIA/soma-retargeter](https://github.com/NVIDIA/soma-retargeter)
  - [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) & [LuwuDynamics/xgoduck_rl](https://github.com/LuwuDynamics/xgoduck_rl)
