# General Choreography Guidance (`CHOREOGRAPHY.md`)

This guide explains how to turn **any song** into a balanced, expressive, beat-locked dance on **Pollen MicroDuck** (`microduck`) or **XGO Duck 870 g** (`xgoduck_870g`) — both for human choreographers and for AI coding agents following `AGENTS.md`.

---

## 1. Musical Structure → Movement Arc

A dance reads as "musical" when body motion mirrors the song's **tempo**, **bar phrasing**, and **energy arc**, not just random movement on top of audio.

1. **Extract the beat grid first (`duck-analyze`):**
   ```bash
   uv run duck-analyze --audio my_song.mp3 --out songs/my_song/timeline.json
   ```
   Check three numbers before authoring `choreo.yaml`:
   - `tempo.bpm` and `tempo.beat_period_s` (`60 / bpm`). Verify it is not half-time or double-time (re-run with `--bpm-hint` if needed).
   - `tempo.downbeat_beat_mod4` so every segment transition lands cleanly on **beat 1 of a 4-beat bar**.
   - `bars[]` energy (`0.0–1.0`) and `sections[]` (`low` / `mid` / `high`).

2. **Design a 4-level energy palette:**

   | Song Section | Typical Energy | Recommended Move Character | Segment `amp` | Cycle Length |
   |---|---:|---|---:|---|
   | **Intro / Outro** | `low` (`< 0.35`) | Ease in/out from `HOME`; subtle robot groove or slow sway | `0.0 -> 0.6` (intro), `0.8 -> 0.0` (outro) | 4 beats |
   | **Verse** | `mid` (`0.35–0.68`) | Smooth hip-sway, head-accent sides, steady pocket | `0.80–1.00` | 4 beats |
   | **Pre-Chorus Break** | `low` / drop | Short contrast move (4 beats) to telegraph the drop | `0.75–0.85` | 2 or 4 beats |
   | **Chorus / Drop** | `high` (`> 0.68`) | Energetic alternating 2-beat moves (e.g. Orange Justice ↔ Floss) | `0.90–1.00` | 2 beats |
   | **Bridge** | `mid` / contrast | Distinct texture (e.g. robotic groove → fast build-up) | `0.85–1.00` | 2 or 4 beats |

3. **Change moves on musical phrase boundaries (every 4, 8, or 16 bars):**
   - Avoid holding a single looping clip for more than 16 bars (64 beats); even swapping between two complementary moves in a chorus (e.g. `OJ` for 4 bars → `FL` for 4 bars → `OJ` for 4 bars) keeps the choreography lively.
   - `duck-build` applies smooth crossfades automatically at every segment boundary so transitions never jerk the servos.

---

## 2. Move Library & Time-Warp Discipline

Each entry under `moves:` in `choreo.yaml` specifies a source `.npz` clip, its natural cycle period in seconds (`period`), and how many song beats one cycle should occupy (`beats`):

```yaml
moves:
  HG:  { clip: hips_sides.npz,     period: 2.00, beats: 4, cycles: 2, amp: 0.85 }
  OJ:  { clip: orange_justice.npz, period: 0.98, beats: 2, cycles: 4, amp: 0.85 }
  FL:  { clip: floss.npz,          period: 0.60, beats: 2, cycles: 4, amp: 0.80 }
  RD:  { clip: robot_dance.npz,    period: 1.12, beats: 2, cycles: 4, amp: 0.90 }
```

**Golden Rule — Keep the warp ratio inside `[0.70, 1.40]`:**

```text
warp_ratio = clip_natural_period_s / (beats * beat_period_s)
```

- Example at `129 BPM` (`beat_period_s = 0.465 s`):
  - A `2.00 s` hip-sway clip mapped to `4 beats` (`1.86 s`) gives `warp_ratio = 1.07` (natural, crisp).
  - A `0.98 s` energetic clip mapped to `2 beats` (`0.93 s`) gives `warp_ratio = 1.05` (snappy).
  - Mapping a `2.00 s` clip to `2 beats` (`0.93 s`) gives `warp_ratio = 2.15` — **too fast**: the speed limiter will crush the amplitude and servos will chatter.
- If you do not have mocap clips yet, set `clip: procedural:groove` (see `tests/fixtures/smoke_groove/choreo.yaml`) to prototype the song structure immediately.

---

## 3. Physical Duck Constraints (What Looks Good vs. What Falls)

A desktop bipedal duck is **not** a human dancer — small servo torque limits, gear backlash (`±1.5–3.5°`), 35–65 ms loop latency, and a top-heavy head dictate what survives sim-to-real:

1. **Keep both feet planted flat (`FlatFootConditioner`):**
   - Full-song flat-foot grooves survive `>90%` on hardware-realistic stress tests (`fit32`) with zero unplanned foot lifts.
   - Mid-song hand-overs to a separate walking/marching policy are the #1 failure mode on weak/heavy-head servos; prefer continuous planted-foot dance policies unless you explicitly validate walk hand-backs under REAL-LAT + neck sag.
2. **Center of Mass (CoM) over mid-foot:**
   - Check `com_x_over_midfoot_mm` in the audit JSON emitted by `duck-build`. Keep the median inside **`[-6, +12] mm`** (ideally `+1 to +6 mm` forward).
   - If the duck tips backward (`com_x < -6 mm`), increase `options.trunk_pitch_deg` by `+1.0°` to `+1.5°`:
     - `xgoduck_870g` (heavy AI head): start at `trunk_pitch_deg: 1.5`, `head_pitch_scale: 0.60`.
     - `microduck` (lighter head): start at `trunk_pitch_deg: 0.0`, `head_pitch_scale: 0.85`.
3. **Respect servo velocity and bandwidth caps:**
   - `duck-build` applies a 4 Hz zero-phase low-pass filter and enforces `options.max_qd_deg` (`200 deg/s` for XGO Duck HLS1910, `215 deg/s` for MicroDuck XL330).
   - Check `limiter_frac_below_0p95` in the audit JSON: keep it **`< 0.15`**. If the speed limiter fires heavily, lower that segment's `amp` or double its `beats` per cycle.
4. **Always ease in and out of `HOME`:**
   - Keep `start_hold_beats: 1.0`, `start_fade_beats: 4.0`, `end_fade_beats: 2.0`, and ramp the opening segment from `amp_start: 0.0`.
   - Abrupt motion at `t = 0` excites 5–6 Hz leg oscillation on startup.

---

## 4. Expressive Beat-Locked Accents (Chants, Hooks, Mouth & LED)

Because a duck has no arms, **head choreography is its primary expressive channel**:

- **4-beat chants (like `"Y - M - C - A"`):**
  Add an `accents:` block in `choreo.yaml` referencing beat lists in `timeline.json`:
  ```yaml
  accents:
    from_timeline_key: chants   # list of {start_beat, end_beat, head_yaw_sign: [1, -1, 1, -1]}
    joint: head_yaw
    amp_deg: 25.0
    calm_body: 0.35             # scales leg/hip motion to 35% during the chant
    ramp_beats: 0.75
  ```
  **Why `calm_body: 0.35` matters:** calming the hips while snapping `head_yaw` ±25° on each letter prevents trunk roll from masking the head cue and reduces ankle load at the exact beats viewers look at the duck's face.
- **Training weight for head readability:** SuperMimic's default body orientation reward averages across 9 links, which dilutes head-only error. Keep `SM_HEAD_TRACK="1.5,0.20"` during training (`scripts/train_song.sh`) so head nods and chant shakes track at `0.95–1.0×` amplitude.
- **Optional hardware cues (`song_script.json`):** On robots with a beak servo (motor 34) and head fill LED (such as XGO Duck AI build), trigger short mouth opens (`22–27°`, 80 ms lead) on lyric/section hits and half-beat LED flashes on every chant letter. These never enter the RL policy loop, so you can edit them freely without retraining.

---

## 5. Swapping Music Without Retraining (`duck-align`)

If a pre-trained dance policy already matches your song's **tempo (±5%) and section layout** — for example, deploying the included 129 BPM `examples/ymca/` policy with your own original Village People *"Y.M.C.A."* MP3 — you **do not need to retrain**:

```bash
uv run duck-align \
  --audio /path/to/ymca.mp3 \
  --timeline examples/ymca/timeline.json \
  --out ymca_synced_22k_mono.wav
```

- `duck-align` measures your audio file's actual BPM and beat phase, applies a tiny pitch-preserving `ffmpeg atempo` adjustment (e.g. `127.4 BPM → 129.00 BPM`, ~1.2%) plus an exact lead-in pad/trim so beat 0 (`0.165 s`) and Chorus 1's first `"Y"` (beat 113 = `52.724 s`) land dead-on the policy's head shakes, mouth cues, and LED flashes.
- If your pressing/edit has a different intro length (e.g. album 12" mix vs. 7" single), pass `--first-chant-s <seconds>` (the exact timestamp of the first `"Y"` in Chorus 1 of your MP3) to lock every chorus to the millisecond.

**When to retrain instead:** If your song has a different BPM (>8% away), a different bar structure (e.g. 3/4 waltz, different chorus timestamps), or you want custom moves/accents, author a new `songs/<slug>/choreo.yaml` and run Stages 1–5 of `AGENTS.md`.

---

## 6. Copy-Paste Agent Prompt Recipes

- **New song from scratch:**
  > *"Follow `AGENTS.md` and `CHOREOGRAPHY.md` to analyze `my_song.mp3`, write `songs/my_song/choreo.yaml` matching the song's energy arc with calm-body head accents on the chorus hook, build `dance_backlash28.npz`, train on 1 GPU, and run `reallat` + `fit32` validation."*
- **Deploy the included Y.M.C.A. dance with your own MP3 (zero training):**
  > *"Follow `examples/ymca/deploy/DEPLOY_YMCA.md` to beat-lock my `ymca.mp3` using `duck-align`, check the complete dance with `python examples/ymca/verify.py`, and guide me through `preflight_song.py` deployment."*
- **Tune an existing `choreo.yaml`:**
  > *"Inspect `songs/my_song/dance_backlash28.json`. Reduce `amp` on any segment where the speed limiter clipped, ensure `com_x_over_midfoot_mm` median is between +1 and +6 mm, and add 4-beat `head_yaw` accents at the chorus drops."*
