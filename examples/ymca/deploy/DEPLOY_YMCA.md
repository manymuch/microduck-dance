# Ready-to-Deploy Y.M.C.A. Full-Song Dance (XGO Duck 870 g)

This directory contains a **ready-to-deploy, hardware-validated** full-song dance policy (`3:47`, `129 BPM`, 489 beats, 14 four-beat **Y-M-C-A** head-shake + LED + beak chants) trained with SuperMimic on the **XGO Duck 870 g (AI build)**.

> **Audio note:** Copyrighted music is **not** included in this repository. Supply your own copy of Village People's *"Y.M.C.A."* (`ymca.mp3`) and run `duck-align` below so your pressing's tempo (~127–129 BPM) and intro length lock onto the exact beat grid with **zero retraining**.

---

## Included Files

| File | Size | Purpose |
|---|---:|---|
| `xgoduck_ymca_870g.onnx` | 2.8 MB | Slim `[1, 668] -> [1, 14]` 50 Hz dance policy (`action_alpha = 0.15`) |
| `xgoduck_ymca_870g_motion.npz` | 3.1 MB | 50 Hz 28-DoF backlash reference motion (11,410 frames, `228.18 s`) |
| `ymca_song_script.json` | 18 KB | v6 per-joint safety clamp (`clamp_deg`), 56 Y-M-C-A LED flashes, 74 mouth cues |
| `manifest.json` | 1.2 KB | SHA-256 checksums and simulation benchmark summary |
| `../timeline.json` | 23 KB | Beat grid (`129.00 BPM`, `beat0_s = 0.165 s`, Chorus 1 `"Y"` at `52.724 s`) |

**Validation summary (MuJoCo + BAM HLS1910 + 50–65 ms lag + ±3° gear backlash):**
- `fixed20`: **20/20 (100%)** | `rand32`: **32/32 (100%)** | `fit32` (robot-fitted hard suite): **29/32 (90.6%)**
- Median tilt error vs. reference: **1.17°** | Unplanned foot lifts (>= 5 mm): **0.00** | Chant head-shake ratio: **0.98×**
- Proven on real XGO Duck 870 g hardware (head-sway correlation vs. REAL-LAT sim `r = 0.86–0.89`, lag `< 30 ms`).

---

## Step 1 — Get *"Y.M.C.A."* Audio & Beat-Lock It (Zero Retraining)

Get your own copy of Village People's *"Y.M.C.A."* (`ymca.mp3`) via the official release links:
- **Official release hub (all stores/platforms):** https://VillagePeople.lnk.to/YMCA
- **Amazon Music (MP3 / streaming):** https://music.amazon.com/tracks/B00JNOL4I6
- **Apple Music / iTunes (*Cruisin'*, 1978):** https://music.apple.com/us/song/y-m-c-a/1443926626
- **Official 1978 Music Video (YouTube):** https://www.youtube.com/watch?v=CS9OO0S5w2k

Original 1978 pressings of *"Y.M.C.A."* run around `127.0–127.8 BPM`, and 7" single edits vs. album versions have slightly different intro lengths. `duck-align` applies a ~1% pitch-preserving `ffmpeg atempo` match and aligns Chorus 1's first **"Y"** to beat 113 (`52.724 s`):

```bash
# Auto-detect BPM and align beat 0:
uv run duck-align \
  --audio /path/to/ymca.mp3 \
  --timeline examples/ymca/timeline.json \
  --out ymca_22k_mono.wav

# Recommended if your pressing has a shorter/longer intro (pass the exact second of the first "Y" in Chorus 1):
uv run duck-align \
  --audio /path/to/ymca.mp3 \
  --timeline examples/ymca/timeline.json \
  --first-chant-s 53.40 \
  --out ymca_22k_mono.wav
```

Upload `ymca_22k_mono.wav` to the robot's onboard speaker (or play an `.mp3` generated the same way from an external speaker using `SongClock` cue sync).

---

## Step 2 — Local CPU MuJoCo Verification (Optional, ~30 s)

Verify the exact ONNX, motion `.npz`, and safety clamp on your laptop before touching hardware:

```bash
uv run duck-validate \
  --robot xgoduck_870g \
  --onnx examples/ymca/deploy/xgoduck_ymca_870g.onnx \
  --motion examples/ymca/deploy/xgoduck_ymca_870g_motion.npz \
  --clamp examples/ymca/deploy/ymca_song_script.json \
  --suite reallat
```

---

## Step 3 — Safe Hardware Deployment Checklist

1. **Copy files to the robot controller:**
   - `examples/ymca/deploy/xgoduck_ymca_870g.onnx`
   - `examples/ymca/deploy/xgoduck_ymca_870g_motion.npz`
   - `examples/ymca/deploy/ymca_song_script.json`
   - `examples/ymca/timeline.json` (as `ymca_timeline.json`)
   - `runtime/` (`song_dance.py`, `preflight_song.py`, `trace_check.py`, `song_trace.py`, `kin_tilt.py`, `rl_core.py`)
2. **Pre-flight IMU & servo check (required):** Stand the duck on a flat floor and run `python3 preflight_song.py`. Do **not** launch if IMU vs. leg-kinematic tilt disagrees by more than `±3°` or battery voltage is below `7.0 V`.
3. **First dry run & trace verification (required):** Run the first test with a spotter/catch ready, record a trace with `song_trace.py`, and run `python3 trace_check.py` to confirm the controller's commanded motor targets match offline ONNX replay bit-for-bit (and that `clamp_deg` is active while `prev_action` in `obs[34:48]` stays unclamped).

> **Want to run Y.M.C.A. on Pollen MicroDuck (`microduck`) instead?** Because MicroDuck uses lighter links (`stand_z = 0.1200 m`) and Dynamixel XL330 servos, swap `robot: microduck` in `examples/ymca/choreo.yaml` (set `trunk_pitch_deg: 0.0`, `head_pitch_scale: 0.85`), rebuild with `duck-build`, and train with `ROBOT=microduck bash scripts/train_song.sh`.
