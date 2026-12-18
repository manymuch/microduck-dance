"""Full-song flight recorder for the song dance runtime (v6) on the XGO Duck AI runtime.

Records the WHOLE song (227 s + 3 s pre-roll + 3 s post-roll) at full rate into preallocated numpy arrays and writes one
uncompressed .npz per run in a background thread after the post-roll:

  feedback  every MCU feedback row (100 Hz): measured angles / speeds and the MCU's echoed targets (15 servos), raw and
            filtered IMU, servo-rail voltage, MCU sequence / command sequence / command age, period / work / overruns,
            servo error codes and flags.
  tick      every song control tick (50 Hz, written by SongPerformerPolicy.infer): wall clock, song time, the policy
            inputs (gravity, gyro, angles, speeds as the runtime saw them), the observation without its goal part
            (obs[0:48] + obs[608:668]; obs[48:608] is the reference motion at goal frame k, rebuilt offline from the motion
            file and checked with goal_sum), raw and filtered action, the 15 targets after the clamp, the clamp hit
            mask, mode (dance / walk / idle), mouth target, inference time.
  sent      every command the controller sent while the song ran (wall clock, command seq, feedback seq, 15 targets),
            so the trace check compares tick targets with what went to the MCU.

Memory: about 21 MB for a full song (allocated once per run, freed when the next run starts); CPU: ~20-40 us per
feedback row and per tick on an x86 PC (numpy row writes). Nothing here may raise into the control loop: every entry
point catches its own exceptions, counts them and disables the recorder for the rest of the run.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

PRE_S, POST_S, MAX_SONG_S = 3.0, 3.0, 240.0
FB_HZ, TICK_HZ = 100.0, 50.0
KEEP_FILES = 8
TRACE_DIR = Path(os.environ.get('SONG_TRACE_DIR', str(Path(__file__).resolve().parent / 'song_traces')))
MODES = {'idle': 0, 'dance': 1, 'walk': 2}


def _cap(seconds, hz, margin=1.15):
    return int(math.ceil(seconds * hz * margin)) + 64


class _Stream:
    """Fixed-capacity column store; rows beyond the capacity are dropped (and counted), never reallocated."""

    def __init__(self, n, spec):
        self.n, self.len, self.dropped = n, 0, 0
        self.cols = {k: np.zeros((n,) + tuple(shape), dtype) if shape else np.zeros(n, dtype) for k, (dtype, shape) in spec.items()}

    def row(self):
        if self.len >= self.n:
            self.dropped += 1
            return None
        i = self.len
        self.len += 1
        return i

    def arrays(self, prefix):
        return {f'{prefix}_{k}': v[:self.len] for k, v in self.cols.items()}

    @property
    def nbytes(self):
        return sum(v.nbytes for v in self.cols.values())


FB_SPEC = dict(t=('f8', ()), seq=('i8', ()), sample_us=('i8', ()), imu_us=('i8', ()), command_seq=('i8', ()),
               command_age_us=('i4', ()), period_us=('i4', ()), work_us=('i4', ()), overruns=('i4', ()), flags=('i4', ()),
               mask=('i4', ()), enabled=('i1', ()), battery_mv=('f4', ()), raw_acc=('f4', (3,)), raw_gyro=('f4', (3,)),
               measured_deg=('f4', (15,)), measured_vel_deg_s=('f4', (15,)), mcu_targets_deg=('f4', (15,)),
               servo_errors=('i2', (15,)), grav=('f4', (3,)), gyro_rad_s=('f4', (3,)))
TICK_SPEC = dict(t=('f8', ()), song_t=('f8', ()), infer_ms=('f4', ()), mode=('i1', ()), goal_frame=('i4', ()),
                 goal_sum=('f8', ()), in_grav=('f8', (3,)), in_gyro=('f8', (3,)), in_angles_deg=('f8', (15,)),
                 in_vels_deg=('f8', (15,)), obs_head=('f4', (48,)), obs_rot6d=('f4', (60,)), raw_action=('f4', (14,)),
                 filtered_action=('f4', (14,)), target_deg=('f4', (15,)), clamp_mask=('i2', ()), mouth_deg=('f4', ()))
SENT_SPEC = dict(t=('f8', ()), command_seq=('i8', ()), feedback_seq=('i8', ()), target_deg=('f4', (15,)), command_mode=('i2', ()))


class SongRecorder:
    """One instance per controller. Always-on 3 s feedback pre-roll ring (small); start() at the song cue allocates the
    full-song arrays, finish() at the song end starts the 3 s post-roll, then the file is written in a thread."""

    def __init__(self, enabled=True, trace_dir=None):
        self.enabled = bool(enabled)
        self.dir = Path(trace_dir) if trace_dir else TRACE_DIR
        self.state = 'idle'            # idle | recording | post_roll | writing | written | error
        self.errors, self.last_error = 0, ''
        self.ring = _Stream(_cap(PRE_S, FB_HZ, 1.5), FB_SPEC)
        self.ring_head = 0
        self.fb = self.tick = self.cmds = None
        self.context, self.events = {}, []
        self.file, self.ended_at, self.started_at = None, None, None
        self._prev_hits = 0
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- control-loop entry points (never raise)
    def _fail(self, exc):
        self.errors += 1
        self.last_error = f'{type(exc).__name__}: {exc}'
        if self.errors >= 20:
            self.state = 'error'

    def feedback(self, now, fb, battery_mv, filtered):
        """Every MCU feedback row (controller.receive, under its lock)."""
        if not self.enabled or self.state == 'error':
            return
        try:
            if self.state in ('recording', 'post_roll'):
                st = self.fb
                i = st.row()
                if i is not None:
                    self._write_fb(st.cols, i, now, fb, battery_mv, filtered)
                if self.state == 'post_roll' and now - self.ended_at >= POST_S:
                    self._start_writer()
            else:  # pre-roll ring
                r = self.ring
                i = self.ring_head % r.n
                self.ring_head += 1
                r.len = min(r.n, r.len + 1)
                self._write_fb(r.cols, i, now, fb, battery_mv, filtered)
        except Exception as exc:  # noqa: BLE001 - the recorder must never break the control loop
            self._fail(exc)

    @staticmethod
    def _write_fb(c, i, now, fb, battery_mv, filtered):
        c['t'][i] = now
        c['seq'][i] = fb.seq; c['sample_us'][i] = fb.sample_us; c['imu_us'][i] = fb.imu_us
        c['command_seq'][i] = fb.command_seq; c['command_age_us'][i] = fb.command_age_us
        c['period_us'][i] = fb.period_us; c['work_us'][i] = fb.work_us; c['overruns'][i] = fb.overruns
        c['flags'][i] = fb.flags; c['mask'][i] = fb.mask; c['enabled'][i] = bool(fb.enabled)
        c['battery_mv'][i] = float('nan') if battery_mv is None else battery_mv
        c['raw_acc'][i] = fb.acc; c['raw_gyro'][i] = fb.gyro
        c['measured_deg'][i] = fb.angles; c['measured_vel_deg_s'][i] = fb.velocities; c['mcu_targets_deg'][i] = fb.targets
        se = fb.servo_errors
        c['servo_errors'][i] = tuple(se) if se is not None else (-1,) * 15  # bytes or list of codes
        if filtered:
            c['grav'][i] = filtered['grav']; c['gyro_rad_s'][i] = filtered['gyro_rad']

    def song_tick(self, t_wall, song_t, infer_ms, perf, inputs, target):
        """Every song control tick (SongPerformerPolicy.infer). inputs = (grav, gyro_rad, angles_deg, vels_deg)."""
        if not self.enabled or self.state != 'recording':
            return
        try:
            i = self.tick.row()
            if i is None:
                return
            c = self.tick.cols
            c['t'][i] = t_wall; c['song_t'][i] = song_t; c['infer_ms'][i] = infer_ms
            c['mode'][i] = MODES.get(perf.mode, 9)
            c['in_grav'][i] = inputs[0]; c['in_gyro'][i] = inputs[1]
            c['in_angles_deg'][i] = inputs[2]; c['in_vels_deg'][i] = inputs[3]
            c['target_deg'][i] = target
            c['mouth_deg'][i] = perf.mouth
            if perf.mode == 'dance':
                pol = perf.pol
                o = pol._obs[0]
                c['obs_head'][i] = o[0:48]; c['obs_rot6d'][i] = o[608:668]
                c['goal_sum'][i] = float(o[48:608].sum(dtype=np.float64)); c['goal_frame'][i] = pol.last_goal_frame
                c['raw_action'][i] = pol.prev_action; c['filtered_action'][i] = pol._act_filt
                hits = getattr(pol, 'clamp_hits', 0)
                if hits != self._prev_hits:
                    lo, hi = pol.clamp_lo, pol.clamp_hi
                    tg = np.asarray(target, np.float64)
                    m = 0
                    for j in range(14):
                        if tg[j] <= lo[j] or tg[j] >= hi[j]:
                            m |= 1 << j
                    c['clamp_mask'][i] = m
                    self._prev_hits = hits
            else:
                c['goal_frame'][i] = -1
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def sent(self, t_wall, command_seq, feedback_seq, target, command_mode):
        """Every command the controller sent while the song ran (after _send_motion_locked)."""
        if not self.enabled or self.state != 'recording':
            return
        try:
            i = self.cmds.row()
            if i is not None:
                c = self.cmds.cols
                c['t'][i] = t_wall; c['command_seq'][i] = command_seq; c['feedback_seq'][i] = feedback_seq
                c['target_deg'][i] = target; c['command_mode'][i] = command_mode
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    # ---------------------------------------------------------------- song start / end
    def start(self, now, context):
        """Song cue: allocate the full-song arrays and copy the pre-roll ring into them. Returns False if disabled
        or if the previous file is still being written."""
        if not self.enabled:
            return False
        try:
            if self.state == 'writing':
                return False
            self.fb = _Stream(_cap(PRE_S + MAX_SONG_S + POST_S, FB_HZ), FB_SPEC)
            self.tick = _Stream(_cap(MAX_SONG_S, TICK_HZ), TICK_SPEC)
            self.cmds = _Stream(_cap(MAX_SONG_S, TICK_HZ), SENT_SPEC)
            r, n = self.ring, self.ring.len
            order = [(self.ring_head - n + k) % r.n for k in range(n)]
            for k in order:
                if r.cols['t'][k] >= now - PRE_S:
                    i = self.fb.row()
                    for name, col in r.cols.items():
                        self.fb.cols[name][i] = col[k]
            self.context, self.events = dict(context), [dict(event='song_start', t_mono_s=now)]
            self.started_at, self.ended_at, self.file, self._prev_hits = now, None, None, 0
            self.errors, self.last_error = 0, ''
            self.state = 'recording'
            return True
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
            return False

    def event(self, now, name, **kw):
        if self.state in ('recording', 'post_roll'):
            self.events.append(dict(event=name, t_mono_s=now, **kw))

    def finish(self, now, reason):
        """Song end / stop / cancel: start the 3 s post-roll (feedback only)."""
        if self.state == 'recording':
            self.events.append(dict(event='song_end', t_mono_s=now, reason=reason))
            self.ended_at, self.state = now, 'post_roll'

    # ---------------------------------------------------------------- file
    def _start_writer(self):
        self.state = 'writing'
        threading.Thread(target=self._write, name='song-trace-writer', daemon=True).start()

    def _write(self):
        try:
            try:  # lowest CPU priority for this thread only (Linux), so the control loop keeps its slot
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
            except (AttributeError, OSError):
                pass
            self.dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime('%Y%m%d_%H%M%S', time.gmtime())
            model = str(self.context.get('model', 'song')).replace('.onnx', '')
            path = self.dir / f'song_trace_{stamp}_{model}.npz'
            meta = dict(format='song_trace_v1', context=self.context, events=self.events, modes=MODES,
                        dropped=dict(feedback=self.fb.dropped, tick=self.tick.dropped, sent=self.cmds.dropped),
                        recorder_errors=self.errors, recorder_last_error=self.last_error,
                        fields=dict(feedback=list(FB_SPEC), tick=list(TICK_SPEC), sent=list(SENT_SPEC)))
            arrays = {}
            arrays.update(self.fb.arrays('feedback')); arrays.update(self.tick.arrays('tick')); arrays.update(self.cmds.arrays('sent'))
            tmp = path.with_suffix('.tmp.npz')
            with open(tmp, 'wb') as fh:
                np.savez(fh, meta_json=np.array(json.dumps(meta, default=float)), **arrays)
            os.replace(tmp, path)
            for old in sorted(self.dir.glob('song_trace_*.npz'))[:-KEEP_FILES]:
                try:
                    old.unlink()
                except OSError:
                    pass
            self.file, self.state = str(path), 'written'
        except Exception as exc:  # noqa: BLE001
            self.last_error, self.state = f'write failed: {type(exc).__name__}: {exc}', 'error'
        finally:
            self.fb = self.tick = self.cmds = None   # free ~21 MB

    def status(self):
        st = dict(enabled=self.enabled, state=self.state, file=self.file, dir=str(self.dir), errors=self.errors,
                  last_error=self.last_error)
        if self.fb is not None:
            st.update(rows=dict(feedback=self.fb.len, tick=self.tick.len, sent=self.cmds.len),
                      dropped=dict(feedback=self.fb.dropped, tick=self.tick.dropped, sent=self.cmds.dropped),
                      mbytes=round((self.fb.nbytes + self.tick.nbytes + self.cmds.nbytes) / 1e6, 1))
        try:
            st['files'] = [p.name for p in sorted(self.dir.glob('song_trace_*.npz'))[-KEEP_FILES:]]
        except OSError:
            st['files'] = []
        return st


def load(path):
    """Read a song trace .npz -> (meta dict, {stream: {field: array}})."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z['meta_json']))
    out = {}
    for k in z.files:
        if k == 'meta_json':
            continue
        s, f = k.split('_', 1)
        out.setdefault(s, {})[f] = z[k]
    return meta, out
