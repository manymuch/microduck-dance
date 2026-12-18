"""Full-song dance v6 runtime for the 870 g XGO Duck (AI build) - deployment module.

v6 against the v5 package runtime: one addition in the control path, a per-joint CLAMP of the dance
policy's servo targets to the validated joint ranges (script key 'clamp_deg', motor ID -> [lo, hi] deg). It is a clamp
only (no rate limit, no filter): every target inside the range passes bit-identically; an outlier such as a wild
right-knee target is cut to the range edge. The policy's raw action (its next observation)
is not clamped, exactly as in training and in the validation harness. SongDancePolicy.clamp_hits counts clamped ticks
(per joint in clamp_hits_joint). Also exposed for the full-song trace recorder: last_goal_frame (goal window start).
Everything else is the v5 package runtime unchanged.

v5 package notes:
Full-song dance v5 for the 870 g XGO Duck (AI build) - deployment module (v5: new policy + motion,
same validated control path as v4).

Validated logic: SongDancePolicy, HeadingEstimator, SongScript (incl. march_in_place), SongPerformer.tick and
observe_idle are byte-identical to the simulation-validated v4 runtime. Deployment-only changes (no effect on the validated control path):
- SongPerformer.begin re-applies the song walk model's action-filter alphas from the script at every song start
  (walk.alphas = [0.0, 0.45]: X2 legs / head), so they hold for every run even if something touched the instance.
- SongPerformerPolicy (the controller glue): exposes the active sub-model's observation / raw action for the dance
  trace recorder, status() for /api/status, walk_alphas.
- EyeLight: stop() never blocks the control loop (no thread join under the controller lock; each run owns its stop
  event and UVC file descriptor, the run thread switches the light off), media service URL resolved at start().

v4 against v3 (same choreography, safer hand-overs): the step-segment walk model (X2) runs with the action-filter
alphas from the script (walk.alphas; v3 used the controller's walk alphas 0.35 / 0.8, outside X2's training range
for the head and a 19 ms filter lag on the legs that tips X2 over at 70 ms loop delay); the hand-back gate reads its
wait / thresholds from the script; optional target blend at the dance resume only (walk.resume_blend_s, unset = 0).

v3 against v2: step segments of kind 'march_in_place' (X2 marching in place: X2 does not step with a zero command and
has no gait-clock input, so the script drives it with a beat-locked lateral command that flips sign every half beat,
a small forward trim and a heading hold), and mouth events of kind 'lyric' (vocal accents).

SongDancePolicy  Policy-compatible MotionPlayer for the motion-tracking ONNX ([1,668] -> [1,14]):
                 48 proprio + 620 future-window goal built from the reference NPZ at song time.
SongScript       Timeline-derived schedule (ymca_song_script.json): walk step segments with their command
                 profiles, mouth (motor 34) open/close events, LED schedule.
SongPerformer    One control tick of the song: song policy, or the song walk model (X2) with a scripted
                 [vx, vy, wz] inside a step / march segment (heading closed-loop on the integrated gyro), the
                 hand-back gate after a segment, plus the mouth.
SongPerformerPolicy  Policy-shaped adapter the controller selects while the song runs.
EyeLight         AI-head fill light (USB camera 0c45:636b, UVC control 'gain' 0/1) flashed only inside
                 the chant intervals of the timeline, from its own thread.
MediaAudio       Optional onboard playback of the uploaded song (media service).
SongClock        start cue + configurable audio offset.
"""
from __future__ import annotations

import fcntl
import glob
import hashlib
import json
import math
import os
import struct
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

PYTHON_DIR = Path(__file__).resolve().parent
NUM_GOAL_FRAMES, GOAL_FRAME_STRIDE = 10, 5
OBS_DIM, ACTION_DIM = 48 + NUM_GOAL_FRAMES * (56 + 6), 14  # 668


def _quat_to_mat(q):  # (..., 4) wxyz -> (..., 3, 3)
    w, x, y, z = np.moveaxis(np.asarray(q, np.float64), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _tilt_from_grav(g):
    """Body orientation without yaw from the body-frame gravity direction (ImuFilter.grav)."""
    gx, gy, gz = (float(v) for v in g)
    pitch, roll = math.atan2(gx, math.hypot(gy, gz)), math.atan2(-gy, -gz)
    cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return ry @ rx


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SongDancePolicy:
    """Drop-in for policy.Policy in the controller's dance path; set `song_time` before every infer()."""

    YAW_TAU_S = 10.0     # leaky yaw-error estimate: a residual gyro bias b only gives a constant b*tau offset
    YAW_LIMIT = math.radians(30.0)

    def __init__(self):
        self.action_scale, self.action_alpha, self.action_alpha_head = 1.0, 0.15, 0.15
        self.session = None
        self.file = ''
        self.song_time = 0.0
        self.clamp_lo = self.clamp_hi = None  # (15,) deg in motor order (v6), None = no clamp
        self.clamp_hits = 0
        self.clamp_hits_joint = np.zeros(15, np.int64)
        self.last_goal_frame = -1
        self.reset_action_filter()

    def set_clamp(self, lo_deg, hi_deg):
        """Per-joint target clamp, 15 values each in motor order (the mouth is never clamped here)."""
        lo, hi = np.asarray(lo_deg, np.float64).reshape(15), np.asarray(hi_deg, np.float64).reshape(15)
        if not (np.all(lo < hi) and np.all(np.isfinite(lo[:14])) and np.all(np.isfinite(hi[:14]))):
            raise ValueError('clamp: need finite lo < hi for the 14 servos')
        lo[14], hi[14] = -np.inf, np.inf
        self.clamp_lo, self.clamp_hi = lo, hi
        self.clamp_hits, self.clamp_hits_joint = 0, np.zeros(15, np.int64)

    @property
    def loaded(self):
        return self.session is not None

    @property
    def default_deg(self):
        return self.action_to_deg(np.zeros(ACTION_DIM, np.float32))

    def load(self, onnx_path, motion_path, *, check_hash=True):
        import onnxruntime as ort
        p, mp = Path(onnx_path), Path(motion_path)
        p = p if p.is_file() else PYTHON_DIR / p.name
        mp = mp if mp.is_file() else PYTHON_DIR / mp.name
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess = ort.InferenceSession(str(p), sess_options=opts, providers=['CPUExecutionProvider'])
            ins, outs = sess.get_inputs(), sess.get_outputs()
            if ins[0].shape[-1] != OBS_DIM or outs[0].shape[-1] != ACTION_DIM:
                raise ValueError(f'expected obs [1,{OBS_DIM}] -> actions [1,14], got {ins[0].shape} -> {outs[0].shape}')
            meta = sess.get_modelmeta().custom_metadata_map
            home = np.array([float(v) for v in meta['default_joint_pos'].split(',')], np.float32)
            if home.shape != (ACTION_DIM,):
                raise ValueError('default_joint_pos must hold 14 radians in policy order')
            if check_hash and meta.get('motion_sha256') and meta['motion_sha256'] != sha256(mp):
                raise ValueError(f'{mp.name} does not match the motion this policy was trained on')
            z = np.load(mp)
            self.fps = float(z['fps'])
            jp, jv = z['joint_pos'].astype(np.float32), z['joint_vel'].astype(np.float32)
            self._content = np.concatenate([jp, jv], axis=1)            # (T, 56): goal frame content
            R = _quat_to_mat(z['root_quat_w'])                           # (T, 3, 3)
            self._ref_yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
            self._ref_tilt = np.einsum('tji,tjk->tik', np.stack([_rz(a) for a in self._ref_yaw]), R)  # Rz(-yaw) R
            self._ref_yaw_rate = np.gradient(self._ref_yaw) * self.fps
            self.n_frames = len(jp)
            self.duration_s = (self.n_frames - 1) / self.fps
        except Exception as exc:  # noqa: BLE001 - surfaced to the controller like Policy.load
            self.session = None
            return False, str(exc)
        self.session, self.home_deg, self.meta = sess, np.rad2deg(home), meta
        self._in, self._out = ins[0].name, outs[0].name
        self._obs = np.zeros((1, OBS_DIM), np.float32)
        self.file = p.name
        self.obs_history = 1
        self.warm(12)
        self.reset_action_filter()
        return True, f'{p.name} in={OBS_DIM} out=14 motion={mp.name} {self.duration_s:.1f}s'

    def warm(self, runs=1):
        if self.session is None:
            return None
        feed = {self._in: np.zeros((1, OBS_DIM), np.float32)}
        for _ in range(max(1, runs)):
            out = self.session.run([self._out], feed)[0]
        return out

    def reset_action_filter(self):
        self.prev_action = np.zeros(ACTION_DIM, np.float32)
        self._act_filt = np.zeros(ACTION_DIM, np.float32)
        self.yaw_err = 0.0
        self._last_t = None
        # gyro-z bias: average of the world-z rate while the duck stood before the cue (observe_idle)
        self.gyro_bias_z = getattr(self, 'idle_bias_z', 0.0)

    IDLE_TAU_S = 2.0

    def observe_idle(self, grav, gyro_rad, dt=0.02):
        """Call every control tick while NOT dancing (duck standing): tracks the gyro-z bias for the yaw estimate."""
        rate = float(_tilt_from_grav(grav)[2] @ np.asarray(gyro_rad, np.float64))
        a = min(1.0, dt / self.IDLE_TAU_S)
        self.idle_bias_z = (1 - a) * getattr(self, 'idle_bias_z', rate) + a * rate
        self.idle_bias_z = min(max(self.idle_bias_z, -0.05), 0.05)  # |bias| <= ~3 deg/s

    def set_action_alphas(self, *, leg=None, head=None):
        leg = self.action_alpha if leg is None else float(leg)
        head = self.action_alpha_head if head is None else float(head)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (leg, head)):
            raise ValueError('action alpha must be within [0,1]')
        self.action_alpha, self.action_alpha_head = leg, head
        return leg, head

    def frame_index(self, t):
        return int(min(max(round(t * self.fps), 0), self.n_frames - 1))

    def build_obs(self, grav, gyro_rad, angles_deg, vels_deg, *, true_yaw_err=None):
        import rl_core
        k = self.frame_index(self.song_time)
        idx = np.minimum(k + GOAL_FRAME_STRIDE * np.arange(NUM_GOAL_FRAMES), self.n_frames - 1)
        tilt = _tilt_from_grav(grav)
        w = np.asarray(gyro_rad, np.float64)
        dt = 0.02 if self._last_t is None else min(max(self.song_time - self._last_t, 0.0), 0.1)
        self._last_t = self.song_time
        if true_yaw_err is None:
            yaw_rate = float(tilt[2] @ w)  # world z rate from body rates
            yaw_rate -= self.gyro_bias_z
            self.yaw_err += dt * (yaw_rate - self._ref_yaw_rate[k]) - dt * self.yaw_err / self.YAW_TAU_S
            self.yaw_err = min(max(self.yaw_err, -self.YAW_LIMIT), self.YAW_LIMIT)
        else:
            self.yaw_err = float(true_yaw_err)
        # rel_ori_j = R_robot^T R_ref_j with R_robot = Rz(yaw_ref_k + e) tilt and R_ref_j = Rz(yaw_ref_j) tilt_ref_j
        dyaw = self._ref_yaw[idx] - self._ref_yaw[k] - self.yaw_err
        rel = np.stack([tilt.T @ _rz(a) @ self._ref_tilt[j] for a, j in zip(dyaw, idx)])  # (10, 3, 3)
        q_rel, qd = rl_core.policy_from_state(rl_core.State([0.0] * 3, [0.0] * 3, list(angles_deg), list(vels_deg)), self.home_deg)
        o = self._obs[0]
        o[0:3], o[3:6] = grav, gyro_rad
        o[6:20], o[20:34], o[34:48] = q_rel, qd, self.prev_action
        o[48:608] = self._content[idx].reshape(-1)
        o[608:668] = rel[:, :, :2].reshape(-1)
        self.last_goal_frame = k
        if not np.isfinite(o).all():
            raise ValueError('observation contains NaN or Inf')
        return self._obs

    def infer(self, grav, gyro_rad, angles_deg, vels_deg, cmd=None, head=None, *, action_alphas=None, true_yaw_err=None):
        if self.session is None:
            return None
        self.build_obs(grav, gyro_rad, angles_deg, vels_deg, true_yaw_err=true_yaw_err)
        action = self.session.run([self._out], {self._in: self._obs})[0].reshape(ACTION_DIM)
        if not np.isfinite(action).all():
            raise ValueError('model output contains NaN or Inf')
        self.prev_action[:] = action
        leg_a, head_a = action_alphas or (self.action_alpha, self.action_alpha_head)
        for sl, a in ((slice(0, 5), leg_a), (slice(5, 9), head_a), (slice(9, 14), leg_a)):
            self._act_filt[sl] = a * self._act_filt[sl] + (1 - a) * action[sl]
        return self._act_filt.copy()

    def action_to_deg(self, action, *, action_scale=None):
        import rl_core
        deg = rl_core.action_to_deg(np.asarray(action, np.float32), home_deg=self.home_deg,
                                    action_scale=self.action_scale if action_scale is None else action_scale)
        if self.clamp_lo is None:
            return deg
        a = np.asarray(deg, np.float64)
        out = np.minimum(np.maximum(a, self.clamp_lo), self.clamp_hi)
        hit = out != a
        if hit.any():
            self.clamp_hits += 1
            self.clamp_hits_joint += hit
            return out.tolist() if isinstance(deg, list) else out.astype(np.asarray(deg).dtype)
        return deg


def clamp_from_script(data):
    """(lo15, hi15) deg in motor order from a script dict's 'clamp_deg' {motor id: [lo, hi]} (14 servos), or None."""
    c = data.get('clamp_deg')
    if not c:
        return None
    ids = [10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33, 34]
    lo, hi = np.full(15, -np.inf), np.full(15, np.inf)
    for k, (a, b) in c.items():
        i = ids.index(int(k))
        if i == 14:
            raise ValueError('clamp_deg: the mouth (34) is not clamped')
        lo[i], hi[i] = float(a), float(b)
    if not np.all(np.isfinite(lo[:14])) or not np.all(np.isfinite(hi[:14])):
        raise ValueError('clamp_deg must cover all 14 servos')
    return lo, hi


def _smoothstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _expmap(v):
    """Rotation matrix of the rotation vector v (Rodrigues)."""
    th = float(np.linalg.norm(v))
    if th < 1e-9:
        return np.eye(3)
    k = np.asarray(v, np.float64) / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


class HeadingEstimator:
    """Body-to-world rotation integrated from the gyro (minus the standing bias) with a slow pull of its tilt
    toward ImuFilter.grav; heading = its yaw. Much less yaw drift during dancing than tilt(grav)[2] . gyro."""

    def __init__(self, k_tilt=0.02):
        self.k = k_tilt
        self.R = np.eye(3)
        self.bias = np.zeros(3)

    def reset(self, grav, bias):
        self.R = _tilt_from_grav(grav)
        self.bias = np.asarray(bias, np.float64).copy()

    def update(self, grav, gyro_rad, dt):
        self.R = self.R @ _expmap((np.asarray(gyro_rad, np.float64) - self.bias) * dt)
        g_pred = self.R.T @ np.array([0.0, 0.0, -1.0])
        g = np.asarray(grav, np.float64); g = g / max(np.linalg.norm(g), 1e-9)
        self.R = self.R @ _expmap(-self.k * np.cross(g_pred, g))
        u, _, vt = np.linalg.svd(self.R); self.R = u @ vt  # keep it orthonormal
        return math.atan2(self.R[1, 0], self.R[0, 0])


class SongScript:
    """Step segments and mouth events of the song (times in song seconds)."""

    MOUTH_INDEX = 14  # rl_core.MOTOR_IDS.index(34)
    MOUTH_MIN_DEG, MOUTH_MAX_DEG = -3.0, 30.0

    def __init__(self, data: dict):
        self.data = data
        self.beat_s = float(data['beat_period_s'])
        self.segments = sorted(data.get('segments', []), key=lambda g: g['t0'])
        self.mouth_events = sorted(data.get('mouth', {}).get('events', []), key=lambda e: e['t'])
        self._mt = np.array([e['t'] for e in self.mouth_events], np.float64)
        self.walk = data.get('walk', {})

    @classmethod
    def load(cls, path):
        p = Path(path)
        p = p if p.is_file() else PYTHON_DIR / p.name
        return cls(json.loads(p.read_text()))

    def segment_at(self, t):
        for g in self.segments:
            if g['t0'] <= t < g['t1']:
                return g, t - g['t0']
        return None, 0.0

    def mouth_deg(self, t):
        """Raised-cosine open / hold / close per event; the opening starts lead_s before the event time."""
        if not len(self._mt):
            return 0.0
        i = int(np.searchsorted(self._mt, t + 1.0)) - 1
        out = 0.0
        for e in self.mouth_events[max(0, i - 2):i + 1]:
            u = t - (e['t'] - e['lead_s'])
            if u < 0:
                continue
            o, h, c = e['open_s'], e['hold_s'], e['close_s']
            if u < o:
                v = 0.5 * (1 - math.cos(math.pi * u / o))
            elif u < o + h:
                v = 1.0
            elif u < o + h + c:
                v = 0.5 * (1 + math.cos(math.pi * (u - o - h) / c))
            else:
                v = 0.0
            out = max(out, v * e['deg'])
        return float(min(max(out, self.MOUTH_MIN_DEG), self.MOUTH_MAX_DEG))

    def walk_twist(self, seg, t_rel, heading, seg_heading0):
        """[vx, vy, wz] inside a step segment. Two halves; each moves for (half - settle) then stands still."""
        w = self.walk
        T = seg.get('t1_moves', seg['t1']) - seg['t0']; half = 0.5 * T
        if t_rel >= T:  # after the moves (last segment): stand still in the walk model until the song ends
            return [0.0, 0.0, 0.0]
        settle, ramp_up, ramp_dn = w.get('settle_beats', 0.5) * self.beat_s, w.get('ramp_up_beats', 0.5) * self.beat_s, w.get('ramp_down_beats', 1.0) * self.beat_s
        k_h, wz_max, v = w.get('heading_gain', 1.5), w.get('wz_max', 1.0), w.get('vx', 0.12)
        second = t_rel >= half
        tt = t_rel - half if second else t_rel
        move = half - settle
        prof = 0.0 if tt >= move else min(1.0, tt / ramp_up, (move - tt) / ramp_dn)
        kind = seg['kind']
        if kind == 'march_in_place':
            return self.march_twist(seg, t_rel, heading)
        if kind in ('forward_back', 'back_forward'):
            sign = 1.0 if (kind == 'forward_back') != second else -1.0
            wz = min(max(k_h * _wrap(seg_heading0 - heading), -0.5), 0.5)
            speed = v if sign > 0 else w.get('vx_back', v)  # the walk model covers more ground backward per unit command
            if tt < w.get('kick_beats', 1.0) * self.beat_s:  # start from standstill: the model ignores small commands
                speed = max(speed, w.get('vx_kick', v))
            return [sign * speed * max(prof, 0.0), 0.0, wz]
        turn = math.radians(w.get('turn_deg', 90.0)) * (1.0 if kind == 'turn_left_right' else -1.0)
        if not second:
            start, end = seg_heading0, seg_heading0 + turn
        else:
            start, end = seg_heading0 + turn, seg.get('end_heading', 0.0)  # back to the song-start heading
        u = min(tt / move, 1.0)
        target = start + (end - start) * _smoothstep(u)
        rate = (end - start) * (6 * u * (1 - u)) / move if u < 1.0 else 0.0
        err = _wrap(target - heading)
        wz = rate + k_h * err
        wz_min, deadband = w.get('wz_min', 0.75), math.radians(w.get('deadband_deg', 6.0))
        if abs(wz) < wz_min:  # the walk model barely turns in place below ~0.6 rad/s: turn at wz_min or stop
            wz = math.copysign(wz_min, wz) if (abs(err) > deadband and tt < move) else 0.0
        return [0.0, 0.0, min(max(wz, -wz_max), wz_max)]


def _march_twist(self, seg, t_rel, heading):
    """Marching in place with the X2 walk model: vy = +-A, sign flipped on every half beat of the song grid (the
    first, partial half-cycle at half amplitude), vx = forward trim (X2 drifts backward when it steps on the spot),
    wz = heading hold toward seg['end_heading'] (song-start heading). Zero command for the last settle beat(s)."""
    w = self.walk
    T = seg.get('t1_moves', seg['t1']) - seg['t0']
    settle = w.get('march_settle_beats', 1.0) * self.beat_s
    if t_rel >= T - settle:
        return [0.0, 0.0, 0.0]
    stand = w.get('march_start_beats', 0.0) * self.beat_s  # zero command first: X2 starts cold (fresh history)
    if t_rel < stand:
        return [0.0, 0.0, 0.0]
    t_song = seg['t0'] + t_rel
    half = int(math.floor((t_song - float(self.data['beat0_s'])) / (0.5 * self.beat_s)))
    first = int(math.floor((seg['t0'] + stand - float(self.data['beat0_s'])) / (0.5 * self.beat_s)))
    sign = float(seg.get('start_sign', 1.0)) * (1.0 if (half - first) % 2 == 0 else -1.0)
    amp = w.get('march_vy', 0.10) * (w.get('march_first_scale', 0.5) if half == first else 1.0)
    taper = w.get('march_taper_beats', 0.0) * self.beat_s  # fade the lateral push out before the settle
    if taper > 0:
        amp *= min(1.0, max(0.0, (T - settle - t_rel) / taper))
    k_h, wz_max = w.get('march_heading_gain', 1.5), w.get('march_wz_max', 0.6)
    wz = min(max(k_h * _wrap(seg.get('end_heading', 0.0) - heading), -wz_max), wz_max)
    return [w.get('march_vx_trim', 0.02), sign * amp, wz]


SongScript.march_twist = _march_twist


class SongPerformer:
    """Runs one song tick the way the controller does. walk_policy: a dedicated policy.Policy of the song walk
    model (X2); its alphas come from the script (walk.alphas), never from the controller's walk settings."""

    def __init__(self, song_policy, walk_policy, script: SongScript, *, blend_s=0.0):
        self.pol, self.walk, self.script = song_policy, walk_policy, script
        cl = clamp_from_script(script.data)
        if cl is not None:  # v6: per-joint target clamp of the dance policy (validated joint ranges)
            song_policy.set_clamp(*cl)
        self.blend_s = float(blend_s)
        self.resume_blend_s = float(script.walk.get('resume_blend_s', 0.0))
        al = script.walk.get('alphas')
        if al is not None and walk_policy is not None:  # song walk model only (a dedicated Policy instance)
            walk_policy.set_action_alphas(leg=float(al[0]), head=float(al[1]))
        self.home_deg = song_policy.home_deg
        self.duration_s = song_policy.duration_s
        self.mode = 'idle'
        self._seg = None
        self.heading = 0.0
        self._last_t = None
        self._last_tgt = None
        self._switch_t = None
        self._switch_from = None
        self.mouth = 0.0

    IDLE_TAU_S = 2.0

    def observe_idle(self, grav, gyro_rad, dt=0.02):
        self.pol.observe_idle(grav, gyro_rad)
        a = min(1.0, dt / self.IDLE_TAU_S); w = np.asarray(gyro_rad, np.float64)
        b = getattr(self, 'idle_gyro_bias', None)
        self.idle_gyro_bias = np.clip(w if b is None else (1 - a) * b + a * w, -0.05, 0.05)
        self._idle_grav = list(grav)

    def begin(self, song_time=0.0, last_target=None):
        """Call at the takeover. last_target: the 15 targets the walk model sent last (optional start blend)."""
        al = self.script.walk.get('alphas')
        if al is not None and self.walk is not None:  # deployment: re-apply the song walk alphas at every start
            self.walk.set_action_alphas(leg=float(al[0]), head=float(al[1]))
        self.pol.reset_action_filter()
        self.mode, self._seg, self.heading, self._last_t = 'idle', None, 0.0, None
        self._heading_est = HeadingEstimator()
        self.__dict__.pop('_h_unwrap', None)
        self._heading_est.reset(getattr(self, '_idle_grav', [0.0, 0.0, -1.0]), getattr(self, 'idle_gyro_bias', np.zeros(3)))
        self._switch_t, self._switch_from = song_time, (None if last_target is None else np.asarray(last_target, np.float64))

    @property
    def yaw_err(self):
        return self.pol.yaw_err

    def tick(self, grav, gyro_rad, angles_deg, vels_deg, song_time, *, true_yaw_err=None):
        dt = 0.02 if self._last_t is None else min(max(song_time - self._last_t, 0.0), 0.2)
        self._last_t = song_time
        self.heading = self._heading_est.update(grav, gyro_rad, dt)
        if not hasattr(self, '_h_unwrap'):
            self._h_unwrap, self._h_prev = self.heading, self.heading
        self._h_unwrap += _wrap(self.heading - self._h_prev); self._h_prev = self.heading
        self.heading = self._h_unwrap
        seg, t_rel = self.script.segment_at(song_time)
        self.mouth = self.script.mouth_deg(song_time)
        twist = None
        if seg is None and self.mode == 'walk' and self.walk is not None and self._seg is not None:
            # hand-back gate (v3): keep the walk model standing (zero command) until the trunk is upright and still,
            # for at most handback_max_wait_beats after the segment end (the reference is HOME until +0.5 beat)
            w = self.script.walk
            over = song_time - self._seg['t1']
            g = np.asarray(grav, np.float64); g = g / max(np.linalg.norm(g), 1e-9)
            tilt = math.degrees(math.acos(min(1.0, max(-1.0, -float(g[2])))))
            rate = float(np.linalg.norm(np.asarray(gyro_rad, np.float64)))
            if over < w.get('handback_max_wait_beats', 0.0) * self.script.beat_s and (
                    tilt > w.get('handback_tilt_deg', 6.0) or rate > w.get('handback_gyro_rad', 0.8)):
                act = self.walk.infer(grav, gyro_rad, angles_deg, vels_deg, [0.0, 0.0, 0.0], [0.0] * 4)
                tgt = np.asarray(self.walk.action_to_deg(act), np.float64)
                tgt[self.script.MOUTH_INDEX] = self.mouth
                self._last_tgt = tgt.copy(); self.handback_wait = getattr(self, 'handback_wait', 0) + 1
                return tgt, dict(mode='walk', mouth=self.mouth, twist=[0.0, 0.0, 0.0], heading=self.heading)
        if seg is not None and self.walk is not None:
            if self.mode != 'walk' or self._seg is not seg:
                self.walk.reset_action_filter()
                self._seg, self._seg_heading0 = seg, self.heading
                self._switch_t, self._switch_from = song_time, self._last_tgt
                self.mode = 'walk'
            twist = self.script.walk_twist(seg, t_rel, self.heading, self._seg_heading0)
            act = self.walk.infer(grav, gyro_rad, angles_deg, vels_deg, twist, [0.0] * 4)
            tgt = np.asarray(self.walk.action_to_deg(act), np.float64)
        else:
            if self.mode != 'dance':
                self._resumed = self.mode == 'walk'
                if self.mode == 'walk':
                    self._switch_t, self._switch_from = song_time, self._last_tgt
                self.pol.reset_action_filter()  # also zeroes the yaw estimate: the dance resumes facing where it is
                self.mode, self._seg = 'dance', None
            self.pol.song_time = song_time
            act = self.pol.infer(grav, gyro_rad, angles_deg, vels_deg, true_yaw_err=true_yaw_err)
            tgt = np.asarray(self.pol.action_to_deg(act), np.float64)
        bl = self.resume_blend_s if (self.mode == 'dance' and getattr(self, '_resumed', False)) else self.blend_s
        if bl > 0 and self._switch_from is not None and song_time - self._switch_t < bl:
            w = _smoothstep((song_time - self._switch_t) / bl)
            tgt = (1 - w) * np.asarray(self._switch_from) + w * tgt
        tgt[self.script.MOUTH_INDEX] = self.mouth
        self._last_tgt = tgt.copy()
        return tgt, dict(mode=self.mode, mouth=self.mouth, twist=twist, heading=self.heading)


class SongPerformerPolicy:
    """Policy-shaped adapter for the controller's dance path: set song_time, then infer() returns the 15 targets
    (deg, mouth included) that action_to_deg() passes through. Wraps SongPerformer (song policy + step-segment walk
    model + mouth script). reset_action_filter() = SongPerformer.begin(song_time): the controller calls it on the
    first song tick (policy_needs_reset after the action preparation)."""

    def __init__(self, performer: SongPerformer):
        self.perf = performer
        self.song_time = 0.0
        self.file = performer.pol.file
        self.duration_s = performer.duration_s
        self.home_deg = performer.home_deg
        self.action_alpha, self.action_alpha_head = performer.pol.action_alpha, performer.pol.action_alpha_head
        self.last_info = dict(mode='idle', mouth=0.0, twist=None, heading=0.0)

    @property
    def loaded(self):
        return self.perf.pol.loaded

    def _active(self):
        return self.perf.walk if (self.perf.mode == 'walk' and self.perf.walk is not None) else self.perf.pol

    @property
    def prev_action(self):  # raw output of the sub-model that produced the last target (dance trace)
        return self._active().prev_action

    @property
    def _obs(self):  # observation of that sub-model (668 dance / 915 X2), for the dance trace
        return self._active()._obs

    @property
    def default_deg(self):
        return self.perf.pol.default_deg

    @property
    def mode(self):
        return self.perf.mode

    @property
    def walk_alphas(self):
        w = self.perf.walk
        return None if w is None else (w.action_alpha, w.action_alpha_head)

    def mouth_deg(self, t):
        return self.perf.script.mouth_deg(t)

    def warm(self, runs=1):
        if self.perf.walk is not None:
            self.perf.walk.warm(runs)
        return self.perf.pol.warm(runs)

    def observe_idle(self, grav, gyro_rad):
        self.perf.observe_idle(grav, gyro_rad)

    def reset_action_filter(self):
        rec = self.recorder
        if rec is not None:  # v6: the performer's pre-cue state, so trace_check.py can replay the song tick by tick
            p = self.perf
            rec.event(time.monotonic(), 'begin', song_t=float(self.song_time), idle_bias_z=float(getattr(p.pol, 'idle_bias_z', 0.0)),
                      idle_gyro_bias=[float(x) for x in np.asarray(getattr(p, 'idle_gyro_bias', np.zeros(3)), float)],
                      idle_grav=[float(x) for x in getattr(p, '_idle_grav', [0.0, 0.0, -1.0])])
        self.perf.begin(self.song_time)

    def set_action_alphas(self, *, leg=None, head=None):
        out = self.perf.pol.set_action_alphas(leg=leg, head=head)
        self.action_alpha, self.action_alpha_head = out
        return out

    recorder = None  # v6: song_trace.SongRecorder (full-song flight recorder), set by the controller

    def infer(self, grav, gyro_rad, angles_deg, vels_deg, cmd=None, head=None, **_):
        rec = self.recorder
        t0 = time.monotonic() if rec is not None else 0.0
        tgt, info = self.perf.tick(grav, gyro_rad, angles_deg, vels_deg, self.song_time)
        self.last_info = info
        if rec is not None:
            rec.song_tick(t0, self.song_time, (time.monotonic() - t0) * 1e3, self.perf, (grav, gyro_rad, angles_deg, vels_deg), tgt)
        return tgt

    def action_to_deg(self, action, **_):
        return [float(v) for v in action]

    def status(self):
        p, seg = self.perf, self.perf._seg
        info = self.last_info or {}
        return dict(mode=p.mode, segment=None if seg is None else seg['name'], segment_kind=None if seg is None else seg['kind'],
                    mouth_deg=round(float(p.mouth), 2), twist=info.get('twist'), heading_deg=round(math.degrees(float(p.heading)), 1),
                    handback_wait_ticks=int(getattr(p, 'handback_wait', 0)), walk_alphas=self.walk_alphas,
                    song_alphas=(p.pol.action_alpha, p.pol.action_alpha_head))


def load_song_performer(onnx_path, motion_path, script_path, walk_policy, *, alpha=0.15, check_hash=True):
    """SongPerformerPolicy for the controller. walk_policy: a loaded policy.Policy of the step-segment walk model."""
    pol = SongDancePolicy()
    ok, msg = pol.load(onnx_path, motion_path, check_hash=check_hash)
    if not ok:
        return None, msg
    pol.set_action_alphas(leg=alpha, head=alpha)
    script = SongScript.load(script_path)
    return SongPerformerPolicy(SongPerformer(pol, walk_policy, script)), msg + f'; script {len(script.segments)} step segments, {len(script.mouth_events)} mouth events'


# ---- v6: installed song versions (side by side; each package installs its own model / motion / script / manifest) ----
SONG_VERSION_FILES = (('v5.1', 'song_dance_manifest_v5p1.json'), ('v3.1', 'song_dance_manifest_v3p1.json'))
SONG_SELECT_FILE = 'song_select.json'  # {"default": "v3.1"}: version used by a start request without 'version'


def load_song_version(manifest_name, walk_loader=None, *, alpha=0.15, check_hash=True):
    """SongPerformerPolicy of one installed version from its manifest (file names, script, alpha). The X2 walk model is
    loaded (walk_loader(name)) only if the script has walk / march segments. Raises FileNotFoundError if the manifest is
    not installed, ValueError / RuntimeError on any other problem. The policy carries .version and .manifest."""
    mp = PYTHON_DIR / Path(manifest_name).name
    man = json.loads(mp.read_text())
    for k in ('song_version', 'model', 'motion', 'script'):
        if k not in man:
            raise ValueError(f'{mp.name}: missing {k!r}')
    script = SongScript.load(man['script'])
    walk = None
    if script.segments:
        if walk_loader is None:
            raise RuntimeError(f"{man['script']} has walk segments but no walk model loader was given")
        walk = walk_loader(man.get('walk_model', 'xgoduck_song_walk.onnx'))
    perf, msg = load_song_performer(man['model'], man['motion'], man['script'], walk, alpha=float(man.get('song_alpha', alpha)),
                                    check_hash=check_hash)
    if perf is None:
        raise RuntimeError(msg)
    if man.get('clamp_required', True) and perf.perf.pol.clamp_lo is None:
        raise RuntimeError(f"{man['script']}: no 'clamp_deg' (the v6 runtime requires the validated joint-range clamp)")
    perf.version, perf.manifest = str(man['song_version']), man
    return perf, f"{man['song_version']}: {msg}"


def read_default_version(path=None):
    try:
        return str(json.loads((Path(path) if path else PYTHON_DIR / SONG_SELECT_FILE).read_text())['default'])
    except (OSError, ValueError, KeyError, TypeError):
        return None


class SongClock:
    """Song time = (now - cue) - offset. offset > 0 if the audio is heard later than the cue."""

    def __init__(self, timeline: dict, offset_ms: float = 0.0):
        self.timeline, self.offset_s = timeline, float(offset_ms) / 1000.0
        self.cue = None

    def start(self, now):
        self.cue = now

    def song_time(self, now):
        return None if self.cue is None else now - self.cue - self.offset_s


class EyeLight:
    """AI head fill light following the timeline: on only inside chant intervals (one flash per letter).

    Backends, tried in order: UVC control ioctl on /dev/v4l/by-id/*-video-index0 (USB 0c45:636b, control
    'gain' = lamp 0/1, the same control the official media service uses), then the media service HTTP API
    (POST /api/camera/light {"enabled": bool}, header X-Device-Test: 1). The camera must be capturing for
    the lamp to switch, so each run asks the media service to start capture and keeps it alive.
    start() / stop() return immediately (safe under the controller lock): every run has its own thread, stop
    event and device descriptor; the run thread switches the lamp off when it ends or is stopped.
    """

    V4L2_CID_GAIN = 0x00980913
    VIDIOC_S_CTRL = 0xC008561C
    USB_ID = ('0c45', '636b')

    def __init__(self, on_off_s, *, media_url=None, lead_ms=0.0, prestart_s=3.0, log=print):
        self.edges = sorted([(float(a), True) for a, _ in on_off_s] + [(float(b), False) for _, b in on_off_s])
        self._media_url = media_url
        self.lead_s, self.prestart_s, self.log = float(lead_ms) / 1000.0, prestart_s, log
        self._run_stop = None
        self._thread = None
        self._fd = None  # descriptor for direct set() calls (verify script); runs use their own
        self.state = dict(backend=None, on=False, errors=0, flashes=0, last_error='', runs=0)

    @property
    def media_url(self):
        return self._media_url or os.environ.get('DUCK_MEDIA_URL') or self._default_media_url()

    @staticmethod
    def _default_media_url():
        try:
            from media_proxy import media_url
            return media_url()
        except Exception:  # noqa: BLE001
            return 'http://127.0.0.1:9528'

    def _http(self, path, body=None, timeout=1.5):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f'{self.media_url}/api/{path}', data=data, method='POST' if body is not None else 'GET',
                                     headers={'Content-Type': 'application/json', 'X-Device-Test': '1'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b'{}')

    def _open_uvc(self):
        for dev in sorted(glob.glob('/dev/v4l/by-id/*-video-index0')):
            node = Path('/sys/class/video4linux') / Path(os.path.realpath(dev)).name / 'device'
            try:
                node = node.resolve(strict=True)
                ids = next(((p / 'idVendor').read_text().strip().lower(), (p / 'idProduct').read_text().strip().lower())
                           for p in (node, *node.parents) if (p / 'idVendor').is_file())
                if ids == self.USB_ID:
                    return os.open(dev, os.O_RDWR | os.O_NONBLOCK)
            except (OSError, StopIteration):
                continue
        return None

    def _set(self, fd, on):
        """Switch the lamp; returns the descriptor to keep using (None after a UVC error: HTTP from then on)."""
        on = bool(on)
        try:
            if fd is not None:
                fcntl.ioctl(fd, self.VIDIOC_S_CTRL, struct.pack('Ii', self.V4L2_CID_GAIN, int(on)))
                self.state['backend'] = 'uvc'
            else:
                self._http('camera/light', {'enabled': on}, timeout=2.0)
                self.state['backend'] = 'http'
            self.state['on'] = on
            self.state['flashes'] += int(on)
        except Exception as exc:  # noqa: BLE001 - LED errors never touch motion
            self.state['errors'] += 1
            self.state['last_error'] = str(exc)[:200]
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
        return fd

    def set(self, on: bool):
        self._fd = self._set(self._fd, on)

    def start(self, cue_mono, offset_s=0.0):
        """Schedule the flashes for a song whose t=0 is at cue_mono + offset_s (monotonic seconds)."""
        self.stop()
        stop = threading.Event()
        self._run_stop = stop
        self.state['runs'] += 1
        self._thread = threading.Thread(target=self._run, args=(cue_mono + offset_s, stop), name='eye-light', daemon=True)
        self._thread.start()

    def stop(self):
        """Non-blocking: the run thread wakes at once, switches the lamp off and resyncs the media service."""
        if self._run_stop is not None:
            self._run_stop.set()
        self._run_stop = None
        self._thread = None

    def _run(self, t0, stop):
        started_camera = False
        fd = None
        try:
            try:
                st = self._http('status')
                if not (st.get('camera') or {}).get('running'):
                    self._http('camera/start', {}); started_camera = True
            except Exception as exc:  # noqa: BLE001
                self.state['last_error'] = f'media service: {exc}'[:200]
            if stop.is_set():
                return
            fd = self._open_uvc()
            fd = self._set(fd, False)
            keepalive = time.monotonic()
            for t_edge, on in self.edges:
                while not stop.is_set():
                    now = time.monotonic()
                    wait = t0 + t_edge - self.lead_s - now
                    if now - keepalive > 8.0:  # media service releases an unwatched camera after 20 s
                        try:
                            self._http('camera/start', {}, timeout=0.5)
                        except Exception:  # noqa: BLE001
                            pass
                        keepalive = time.monotonic()
                    if wait <= 0:
                        break
                    stop.wait(min(wait, 0.5))
                if stop.is_set():
                    break
                if time.monotonic() - (t0 + t_edge - self.lead_s) < 0.25:  # skip edges we are far behind on
                    fd = self._set(fd, on)
        finally:
            fd = self._set(fd, False)
            try:
                self._http('camera/light', {'enabled': False}, timeout=2.0)  # resync the media service state
                if started_camera:
                    self._http('camera/stop', {}, timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass


class MediaAudio:
    """Optional onboard playback through the AI head speakers (media service: uploaded WAV, aplay)."""

    def __init__(self, media_url=None):
        self.media_url = media_url or os.environ.get('DUCK_MEDIA_URL') or EyeLight._default_media_url()

    def _post(self, path, body, timeout=3.0):
        req = urllib.request.Request(f'{self.media_url}/api/{path}', data=json.dumps(body).encode(), method='POST',
                                     headers={'Content-Type': 'application/json', 'X-Device-Test': '1'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b'{}')

    def play_upload(self, volume=None):
        """Start the uploaded song; returns time.monotonic() right after aplay was spawned."""
        body = {'source': 'upload'} if volume is None else {'source': 'upload', 'volume': int(volume)}
        st = self._post('audio/play', body)
        if not (st.get('audio') or {}).get('uploaded') and st.get('uploaded') is None:
            pass
        return time.monotonic()

    def stop(self):
        try:
            self._post('audio/stop', {}, timeout=2.0)
        except Exception:  # noqa: BLE001
            pass


def load_song_assets(timeline_path='ymca_timeline.json'):
    p = Path(timeline_path)
    p = p if p.is_file() else PYTHON_DIR / p.name
    return json.loads(p.read_text())
