#!/usr/bin/env python3
"""Build a 50 Hz, 28-DoF backlash reference dance (.npz) from a declarative choreo.yaml + timeline.json.

Works for any song and both Pollen MicroDuck and XGO Duck 870g:
- Time-warps each move clip so an integer number of clip cycles spans an integer number of song beats.
- Crossfades loop seams and segment boundaries cleanly.
- Applies optional beat-locked head accents (with calm legs) from choreo.yaml or timeline.json.
- Enforces 4 Hz zero-phase LPF, feet-flat root orientation, CoM trunk-pitch trim, <= max_qd_deg speed cap,
  gentle HOME start/end, exact MuJoCo sole grounding, and 14 -> 28 backlash joint packing.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R

from duckdance.robot import (
    HEAD_STEADY14,
    IDX14,
    J14,
    LEGS14,
    RobotProfile,
    flat_root_orientations,
    ground_and_pack_28,
    joint_limits_14,
    load_mujoco_model,
    load_profile,
    smoothstep,
)
from duckdance.smoke_groove import synthesize_groove


class Clip:
    def __init__(self, arrays: dict[str, np.ndarray], model: mujoco.MjModel, *, trim_active: bool = True):
        self.fps = float(arrays["fps"])
        names = [str(x) for x in arrays["joint_names"]]
        q = arrays["joint_pos"][:, [names.index(j) for j in J14]].astype(np.float64)
        pos = arrays["root_pos_w"].astype(np.float64)
        rot = R.from_quat(arrays["root_quat_w"][:, [1, 2, 3, 0]].astype(np.float64))

        if trim_active and len(q) > int(0.8 * self.fps):
            sp = uniform_filter1d(np.linalg.norm(np.gradient(q, axis=0), axis=1), max(1, int(0.4 * self.fps)))
            act = np.where(sp > 0.25 * np.percentile(sp, 95))[0]
            if len(act) >= 10:
                i0, i1 = int(act[0]), int(act[-1]) + 1
                q, pos, rot = q[i0:i1], pos[i0:i1], rot[i0:i1]

        t = np.arange(len(q), dtype=np.float64) / self.fps
        if len(t) > 2:
            eul = rot.as_euler("ZYX")
            yaw = np.unwrap(eul[:, 0])
            yfit = np.polyval(np.polyfit(t, yaw, 1), t)
            rot = R.from_euler("z", -yfit[:, None]) * rot
            px_fit = np.polyval(np.polyfit(t, pos[:, 0], 1), t)
            py_fit = np.polyval(np.polyfit(t, pos[:, 1], 1), t)
            xy = np.c_[pos[:, 0] - px_fit, pos[:, 1] - py_fit]
            xy = R.from_euler("z", -yfit[:, None]).apply(np.c_[xy, np.zeros(len(xy))])[:, :2]
            pos = np.c_[xy - xy.mean(0), pos[:, 2]]

        lim = joint_limits_14(model)
        q = np.clip(q, lim[:, 0], lim[:, 1])
        self.q, self.pos, self.rot, self.t = q, pos, rot, t
        self.rv = rot.as_rotvec()
        self.dur = float(t[-1]) if len(t) else 0.0
        self.z_ref = float(np.median(pos[:, 2]))
        n40 = max(2, int(0.4 * len(q)))
        zs = uniform_filter1d(pos[:, 2], 3)
        self.anchor = float(t[int(np.argmin(zs[:n40]))])

    def state(self, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tau = np.clip(tau, 0.0, self.dur)
        q = np.stack([np.interp(tau, self.t, self.q[:, j]) for j in range(14)], 1)
        p = np.stack([np.interp(tau, self.t, self.pos[:, j]) for j in range(3)], 1)
        rv = np.stack([np.interp(tau, self.t, self.rv[:, j]) for j in range(3)], 1)
        return q, p, rv


def _move_state(clip: Clip, mv: dict, u_beats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tc = float(mv["period"])
    nb = float(mv["beats"])
    k_cyc = float(mv.get("cycles", 2))
    cell = k_cyc * tc
    a = float(np.clip(clip.anchor, 0.25 * tc, max(0.25 * tc, clip.dur - cell)))
    phi = np.mod(u_beats / nb, k_cyc)
    s1 = clip.state(a + phi * tc)
    seam = 0.25
    w = smoothstep((phi - (k_cyc - seam)) / seam)
    s2 = clip.state(a + (phi - k_cyc) * tc)
    return tuple((1.0 - w)[:, None] * a_ + w[:, None] * b_ for a_, b_ in zip(s1, s2))


def _amp_scale(home: np.ndarray, q: np.ndarray, p: np.ndarray, rv: np.ndarray, z_ref: float, amp: np.ndarray):
    a = np.asarray(amp)[:, None]
    q = home + a * (q - home)
    p = np.c_[a * p[:, :2], z_ref + a[:, 0:1] * (p[:, 2:3] - z_ref)]
    return q, p, a * rv


def _cos_interp(t: np.ndarray, keys: list[tuple[float, float]]) -> np.ndarray:
    kt = np.array([k[0] for k in keys], dtype=np.float64)
    kv = np.array([k[1] for k in keys], dtype=np.float64)
    out = np.zeros_like(t)
    for i in range(len(kt) - 1):
        m = (t >= kt[i]) & (t < kt[i + 1])
        u = (t[m] - kt[i]) / max(kt[i + 1] - kt[i], 1e-9)
        out[m] = kv[i] + (kv[i + 1] - kv[i]) * 0.5 * (1.0 - np.cos(np.pi * u))
    return out


def _lpf(x: np.ndarray, fps: float, fc: float = 4.0) -> np.ndarray:
    b, a = butter(3, fc / (0.5 * fps), btype="low")
    return filtfilt(b, a, x, axis=0)


def _load_clip(
    mv: dict,
    clips_dir: Path | None,
    profile: RobotProfile,
    model: mujoco.MjModel,
    assets_dir: Path | None,
) -> Clip:
    spec = str(mv["clip"])
    if spec == "procedural:groove":
        arrs, _ = synthesize_groove(profile, duration_s=8.0, bpm=120.0, amp=1.0, fade_s=0.3, assets_dir=assets_dir)
        return Clip(arrs, model, trim_active=False)
    p = Path(spec)
    if not p.is_absolute():
        if clips_dir is None:
            raise FileNotFoundError(f"Relative clip '{spec}' requires --clips-dir")
        p = clips_dir / p
    if not p.exists():
        raise FileNotFoundError(f"Clip not found: {p}")
    return Clip(dict(np.load(p)), model, trim_active=True)


def build_dance(
    choreo_cfg: dict,
    timeline: dict,
    profile: RobotProfile,
    *,
    clips_dir: Path | None = None,
    assets_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    fps = float(choreo_cfg.get("fps", 50.0))
    P = float(timeline["tempo"]["beat_period_s"])
    T0 = float(timeline["tempo"]["beat0_s"])
    song_dur = float(timeline["song"]["duration_s"])
    tail_s = float(choreo_cfg.get("tail_s", 1.0))
    bt = lambda b: T0 + float(b) * P

    defaults = profile.defaults
    opts = choreo_cfg.get("options", {})
    max_qd = math.radians(float(opts.get("max_qd_deg", defaults.get("max_qd_deg", 200.0))))
    global_amp = float(opts.get("global_amp", 1.0))
    head_pitch_scale = float(opts.get("head_pitch_scale", defaults.get("head_pitch_scale", 0.7)))
    head_roll_scale = float(opts.get("head_roll_scale", defaults.get("head_roll_scale", 0.85)))
    trunk_pitch_target = float(opts.get("trunk_pitch_deg", defaults.get("trunk_pitch_deg", 0.0)))
    neck_head_offset_deg = float(opts.get("neck_head_offset_deg", defaults.get("neck_head_offset_deg", 0.0)))
    lpf_hz = float(opts.get("lpf_hz", 4.0))

    model = load_mujoco_model(profile, backlash=True, with_payload=True, assets_dir=assets_dir)
    data = mujoco.MjData(model)
    moves = choreo_cfg["moves"]
    clips = {k: _load_clip(v, clips_dir, profile, model, assets_dir) for k, v in moves.items()}

    n = int(round((song_dur + tail_s) * fps)) + 1
    t = np.arange(n, dtype=np.float64) / fps
    home = profile.home
    zref_home = profile.stand_z

    # ---- Base beat-locked segments with 1-beat smoothstep crossfades
    states = []
    for seg in choreo_cfg["segments"]:
        b0, b1 = float(seg["start_beat"]), float(seg["end_beat"])
        mk = seg["move"]
        a0 = float(seg.get("amp_start", seg.get("amp", 1.0)))
        a1 = float(seg.get("amp_end", seg.get("amp", 1.0)))
        mv, cl = moves[mk], clips[mk]
        ts, te = bt(b0), bt(b1)
        lo, hi = ts - 0.5 * P, te + 0.5 * P
        m = (t >= lo) & (t < hi)
        if not m.any():
            continue
        u = (t[m] - ts) / P
        qs, ps, rs = _move_state(cl, mv, u)
        ramp = a0 + (a1 - a0) * np.clip((t[m] - ts) / max(te - ts, 1e-6), 0.0, 1.0)
        amp = global_amp * float(mv.get("amp", 1.0)) * ramp
        qs, ps, rs = _amp_scale(home, qs, ps, rs, cl.z_ref, amp)
        ps[:, 2] += zref_home - cl.z_ref
        w = smoothstep((t[m] - lo) / P) * (1.0 - smoothstep((t[m] - (te - 0.5 * P)) / P))
        states.append((m, w, qs, ps, rs))

    wsum = np.zeros(n)
    acc_q = np.zeros((n, 14))
    acc_p = np.zeros((n, 3))
    acc_r = np.zeros((n, 3))
    for m, w, qs, ps, rs in states:
        wsum[m] += w
        acc_q[m] += w[:, None] * qs
        acc_p[m] += w[:, None] * ps
        acc_r[m] += w[:, None] * rs
    home_w = np.clip(1.0 - wsum, 0.0, None)
    tot = wsum + home_w
    q = (acc_q + home_w[:, None] * home) / tot[:, None]
    p = (acc_p + home_w[:, None] * np.array([0.0, 0.0, zref_home])) / tot[:, None]
    rv = acc_r / tot[:, None]

    # ---- Optional beat-locked head accents (with calm body)
    accent_cfg = choreo_cfg.get("accents", {})
    calm_w = np.zeros(n)
    accent_joint = str(accent_cfg.get("joint", "head_yaw"))
    accent_idx = IDX14[accent_joint]
    shake = np.zeros(n)
    calm_scale = float(accent_cfg.get("calm_body", 0.35))
    shake_amp = math.radians(float(accent_cfg.get("amp_deg", 25.0)))
    ramp_beats = float(accent_cfg.get("ramp_beats", 0.75))

    accent_events = []
    if accent_cfg.get("from_timeline_key"):
        accent_events.extend(timeline.get(accent_cfg["from_timeline_key"], []))
    accent_events.extend(accent_cfg.get("events", []))

    for ev in accent_events:
        if "letters" in ev:
            times = [float(l["t_grid_s"]) for l in ev["letters"]]
            signs = [float(s) for s in ev.get("head_yaw_sign", [1, -1, 1, -1])]
        else:
            times = [bt(b) for b in ev["beats"]]
            signs = [float(s) for s in ev.get("signs", [1 if i % 2 == 0 else -1 for i in range(len(times))])]
        if not times:
            continue
        t_first, t_last = times[0], times[-1]
        keys = [(t_first - 0.5 * P, 0.0)] + [(ti, si * shake_amp) for ti, si in zip(times, signs)] + [(t_last + P, 0.0)]
        shake += _cos_interp(t, keys)
        ramp_s = max(ramp_beats * P, 1e-4)
        up = smoothstep((t - (t_first - 0.5 * P - ramp_s)) / ramp_s)
        down = 1.0 - smoothstep((t - (t_last + P)) / ramp_s)
        calm_w = np.maximum(calm_w, up * down)

    if accent_events:
        cw = calm_w[:, None]
        q_calm = home + calm_scale * (q - home)
        q[:, LEGS14] = ((1.0 - cw) * q + cw * q_calm)[:, LEGS14]
        steady = [j for j in HEAD_STEADY14 if j != accent_idx]
        q[:, steady] = ((1.0 - cw) * q + cw * home)[:, steady]
        q[:, accent_idx] = (1.0 - calm_w) * q[:, accent_idx] + calm_w * (home[accent_idx] + shake)
        p[:, :2] = (1.0 - cw) * p[:, :2] + cw * calm_scale * p[:, :2]
        p[:, 2] = (1.0 - calm_w) * p[:, 2] + calm_w * (zref_home + calm_scale * (p[:, 2] - zref_home))
        rv = (1.0 - cw) * rv + cw * calm_scale * rv

    # ---- Head scaling, joint-limit clipping, 4 Hz zero-phase LPF
    for jn, sc in (("neck_pitch", head_pitch_scale), ("head_pitch", head_pitch_scale), ("head_roll", head_roll_scale)):
        j = IDX14[jn]
        q[:, j] = home[j] + sc * (q[:, j] - home[j])
    for jn in ("neck_pitch", "head_pitch"):
        q[:, IDX14[jn]] += math.radians(neck_head_offset_deg)

    lim = joint_limits_14(model)
    yaw_ref = np.unwrap(R.from_rotvec(rv).as_euler("ZYX")[:, 0])
    q = _lpf(np.clip(q, lim[:, 0], lim[:, 1]), fps, fc=lpf_hz)
    p = _lpf(p, fps, fc=lpf_hz)
    yaw_ref = _lpf(yaw_ref, fps, fc=lpf_hz)

    # ---- Trunk-pitch CoM trim via symmetric ankle adjustment
    def trunk_pitch(rr: R) -> np.ndarray:
        gb = rr.inv().apply([0.0, 0.0, -1.0])
        return np.degrees(np.arctan2(gb[:, 0], -gb[:, 2]))

    dq = np.zeros(14)
    dq[IDX14["left_ankle"]] = math.radians(1.0)
    dq[IDX14["right_ankle"]] = -math.radians(1.0)
    r_plus, _ = flat_root_orientations(model, data, profile, (home + dq)[None], np.zeros(1))
    r_home, _ = flat_root_orientations(model, data, profile, home[None], np.zeros(1))
    k_ank = float(trunk_pitch(r_plus)[0] - trunk_pitch(r_home)[0])
    for _ in range(2):
        rot, _ = flat_root_orientations(model, data, profile, q, yaw_ref)
        th = trunk_pitch(rot)
        corr = (trunk_pitch_target - _lpf(th, fps, fc=0.4)) / k_ank
        q[:, IDX14["left_ankle"]] += np.radians(corr)
        q[:, IDX14["right_ankle"]] -= np.radians(corr)
    q = np.clip(q, lim[:, 0], lim[:, 1])

    # ---- Iterative servo speed limiter (|qd| <= max_qd)
    gain = np.ones(n)
    for _ in range(6):
        qd = np.abs(np.gradient(q, 1.0 / fps, axis=0))
        ratio = (qd / max_qd).max(1)
        if ratio.max() <= 1.0:
            break
        need = np.minimum(1.0, 1.0 / np.maximum(ratio, 1e-6))
        need = minimum_filter1d(need, max(1, int(0.6 * fps)))
        need = uniform_filter1d(need, max(1, int(0.4 * fps)))
        g = np.minimum(1.0, need * 0.98)
        gain *= g
        q = home + g[:, None] * (q - home)
        yaw_ref = g * yaw_ref
        p[:, :2] = g[:, None] * p[:, :2]
    q = np.clip(q, lim[:, 0], lim[:, 1])

    # ---- Gentle HOME hold at start/end (prevents start-up servo oscillation)
    b_start_hold = float(opts.get("start_hold_beats", 1.0))
    b_start_fade = float(opts.get("start_fade_beats", 4.0))
    last_beat = max(float(s["end_beat"]) for s in choreo_cfg["segments"])
    b_end_fade = float(opts.get("end_fade_beats", 2.0))

    start_fade = 1.0 - smoothstep((t - bt(b_start_hold)) / max(b_start_fade * P, 1e-4))
    end_fade = smoothstep((t - bt(last_beat - b_end_fade)) / max(b_end_fade * P, 1e-4))
    fade = np.clip(np.maximum(start_fade, end_fade), 0.0, 1.0)
    q = (1.0 - fade[:, None]) * q + fade[:, None] * home
    yaw_ref = (1.0 - fade) * yaw_ref
    p[:, :2] = (1.0 - fade[:, None]) * p[:, :2]

    rot, foot_mismatch = flat_root_orientations(model, data, profile, q, yaw_ref)
    rot = R.from_rotvec((1.0 - fade)[:, None] * rot.as_rotvec())

    arrays, audit = ground_and_pack_28(model, data, profile, q, p, rot, fps=fps)
    audit["limiter_min_gain"] = round(float(gain.min()), 4)
    audit["limiter_frac_below_0p95"] = round(float((gain < 0.95).mean()), 4)
    audit["foot_tilt_mismatch_deg_p95"] = round(float(np.degrees(np.percentile(foot_mismatch, 95))), 2)
    audit["n_segments"] = len(choreo_cfg["segments"])
    audit["n_accents"] = len(accent_events)
    return arrays, audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a 50 Hz backlash28 dance .npz from choreo.yaml + timeline.json.")
    ap.add_argument("--choreo", required=True, type=Path, help="Declarative choreo.yaml")
    ap.add_argument("--timeline", required=True, type=Path, help="Song timeline.json from duck-analyze")
    ap.add_argument("--robot", default=None, choices=("microduck", "xgoduck_870g"), help="Override robot in choreo.yaml")
    ap.add_argument("--clips-dir", type=Path, default=None, help="Directory holding retargeted .npz dance clips")
    ap.add_argument("--out", required=True, type=Path, help="Output 50 Hz backlash28 .npz path")
    ap.add_argument("--assets-dir", type=Path, default=None, help="Optional override path to robot STL meshes")
    args = ap.parse_args()

    choreo_cfg = yaml.safe_load(args.choreo.read_text())
    timeline = json.loads(args.timeline.read_text())
    robot_name = args.robot or choreo_cfg.get("robot", "microduck")
    profile = load_profile(robot_name)
    arrays, audit = build_dance(
        choreo_cfg, timeline, profile, clips_dir=args.clips_dir, assets_dir=args.assets_dir
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    audit["out"] = str(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if not k.startswith("per_joint_")}, indent=2))


if __name__ == "__main__":
    main()
