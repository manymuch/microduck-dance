# Integrating Y.M.C.A. with XGO Duck

## Compatibility

This package supplies the motion controller. An XGO host must provide calibrated IMU and motor feedback, command dispatch, audio playback and safety supervision. It does not include firmware, a web app or an automatic motor launcher. A stock single-model loader cannot run the complete performance.

Complete the [offline checks](../README.md) on a PC first. Back up your host source, configuration, models, calibration and boot selection. With the robot supported and torque disabled, copy the **whole** `examples/ymca` directory into your application as a Python package named `ymca`. Keep `timeline.json` next to `deploy/`. Use Python 3.10+, NumPy and ONNX Runtime. The host owns the aligned WAV and its playback clock.

## Connect the control loop

```python
from ymca.deploy.runtime.session import Session

dance = Session()  # verifies the manifest and loads the ensemble once
# Integrate dance.walk as the host's ordinary Walk policy before a trial.
# Register dance.song as host.song_policy and use the same recording clock.
```

1. Run `dance.walk` in normal Walk before cueing. Feed `dance.song.observe_idle(gravity, gyro_rad_s)` at 50 Hz during quiet standing. Preserve the same Walk instance and history. Pass gravity in body coordinates with upright Z near −1, and gyro in radians per second.
2. The host adapter must satisfy [guard](runtime/__init__.py) on every tick. It reads live feedback, IMU timestamps, command age, battery state, encoder episodes, recovery, stall and motion ownership. [The test fixture](../verify.py) documents the field names and units. Never use synthetic values on hardware. Keep the host's low-voltage timer, overcurrent protection, watchdog, torque-off control and independent stop path active.
3. From stable powered Walk with neutral sticks, call `dance.start(host, now)` at the cue. Use monotonic seconds for `now`. Start audio and advance `elapsed` from the same cue, compensating for known playback latency. Never seek or restart mid-song.
4. At 50 Hz call `dance.tick(host, now, elapsed, angles_deg, vels_deg)`. Both vectors contain 15 calibrated channels in servo order 10–14, 20–24, 30–34. Inputs use degrees and degrees per second. Send the returned absolute degree targets through the normal safety layer once, then call `dance.sent(dispatch_time)` on successful dispatch. Route `dance.light` to the head LED on state changes. Motor 34 is already included. Keep the raw policy history separate from clamped targets.
5. Continue the motion clock to 228.18 s for the final settle even after audio ends. On a normal end the next target is `None`. On operator cancellation call `dance.cancel()` immediately. Stop audio, switch off the LED, stop submitting dance commands and return ownership to neutral Walk through the host's normal transition. On any exception or alarm, stop the session and follow the host fault path. Never re-enable torque automatically.

## Commissioning and rollback

Verify the package in shadow mode first. Check the robot's calibration, foot contact, servo diagnostics, command rate and stop controls. Run the host's standing and walking load checks using [preflight_song.py](../../../runtime/preflight_song.py) and a compatible feedback capture. A static package check alone cannot validate the robot. Test cancellation before trying steps. Start on a clear, level, firm surface with fall protection. Review [the yoga-mat failure](../validation/RESULTS.md) before choosing a surface.

If recording is enabled, connect the host recorder before the cue so the begin event captures the Walk history. Use a complete NPZ recording and run from the repository root

```bash
python runtime/trace_check.py /path/to/recording.npz --version ymca
```

This compares the 14 body targets and available sent commands. Verify LED and mouth timing separately. Preserve failed recordings. For rollback, stop the show, support the robot, disable torque, restore the matched host and assets from backup, then verify idle feedback before enabling motion.
