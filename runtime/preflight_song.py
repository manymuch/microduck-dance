#!/usr/bin/env python3
"""Pre-flight check for the full-song dance runtime on the robot. Read only, except --load-test --drive (below).

  python3 preflight_song.py --static .                       # files / hashes / forbidden song-target add-ons in controller.py
  python3 preflight_song.py --capture <dir|zip>             # >= 3 s of the duck STANDING STILL in Walk (zero command) on a
                                                             # level floor, recorded with the trace recorder
  python3 preflight_song.py --live http://127.0.0.1:9527    # the same from GET /api/song_dance/preflight
  python3 preflight_song.py ... --write-calibration NEW.json # also write a corrected IMU calibration record (see DEPLOY.md 4)
  python3 preflight_song.py --live URL --load-test [--drive]  # + HARDWARE check under load: 5 s of feedback while the duck
                                                             # walks forward ~2.5 s and stops (--drive sends the walk command
                                                             # itself: POST /api/command twist [0.15,0,0], web input source);
                                                             # FAIL if the servo rail drops below 7.2 V or the right knee
                                                             # (ID 23) tracks badly (see LOAD_* below)
Hardware checks (after the 2026-12-09 run: right knee ID 23 suspected, rail sag to 6.1 V): right knee standing error
<= 4.0 deg (FAIL; WARN > 3.0), rail >= 7.4 V standing, and with --load-test the rail stays >= 7.2 V and the right knee's
tracking error is not much worse than the left knee's.

IMU check: with both soles flat on a level floor the leg joint angles fix the trunk tilt (kin_tilt.py, the training model).
The IMU gravity the policy sees must agree with it: |pitch| <= 3.0 deg, |roll| <= 2.5 deg. On 2026-12-08 the recalibrated
IMU read -3.5 / -4.1 deg where the legs said +3.6 / -0.7 (error ~7 deg) and the robot fell forward 1.3 s into the song.
Exit status 0 = all checks passed; every FAIL line says what to fix."""
import argparse, hashlib, json, math, re, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kin_tilt as KT  # noqa: E402

MOTOR_IDS = list(KT.MOTOR_IDS)
NAMES = ['L_hip_yaw', 'L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', 'R_hip_yaw', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle',
         'neck', 'head_pitch', 'head_yaw', 'head_roll', 'mouth']
PITCH_TOL, ROLL_TOL = 3.0, 2.5
RK_STAND_FAIL, RK_STAND_WARN = 4.0, 3.0          # right knee (ID 23) standing |target - measured|, deg
LOAD_VMIN = 7.2                                   # servo rail must stay >= this during the load test, V
LOAD_RK_P95, LOAD_RK_VS_LK = 12.0, 4.0            # right knee |target - measured| p95 <= 12 deg and median <= left + 4 deg
def manifests(folder):
    for path in [folder/'manifest.json', *sorted(folder.glob('song_dance_manifest_*.json'))]:
        if path.is_file():
            yield json.loads(path.read_text())['song_version'], path.name

FORBIDDEN = [r'DANCE_INTRO_TARGET_RATE', r'DANCE_TARGET_RATE', r'DANCE_ENTRY_BLEND', r'DANCE_TILT_ERROR', r'DANCE_MAX_BODY_TILT',
             r'DANCE_FORWARD_GOAL_CAP', r'forward_pitch_cap', r'DANCE_PITCH_LOOKAHEAD', r'DANCE_MAX_FORWARD_PITCH', r'DANCE_MAX_BACKWARD_PITCH',
             r'DANCE_INTRO_MAX_TILT_CHANGE', r'DANCE_INTRO_MAX_BACKWARD_CHANGE', r'DANCE_MAX_ROLL', r'8\s*\*\s*(np\.|math\.)?tanh']
fails, warns = [], []


def check(name, ok, detail='', warn_only=False):
    tag = 'ok    ' if ok else ('WARN  ' if warn_only else 'FAIL  ')
    print(tag + name + (f'  [{detail}]' if detail else ''))
    if not ok:
        (warns if warn_only else fails).append(name)


def static(rt):
    rt = Path(rt)
    found = 0
    for tag, mname in manifests(rt):
        if not (rt / mname).is_file():
            continue
        found += 1
        man = json.loads((rt / mname).read_text())
        for name, h in man['sha256'].items():
            p = rt / name
            check(f'{tag}: {name} sha256', p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == h, h[:16])
        scr = json.loads((rt / man['script']).read_text()) if (rt / man['script']).is_file() else {}
        cl = scr.get('clamp_deg') or {}
        check(f'{tag}: script carries the joint-range clamp for all 14 servos', len(cl) == 14 and all(a < b for a, b in cl.values()))
        check(f'{tag}: script has no walk / march segments', len(scr.get('segments', [1])) == 0)
    check('song manifest installed', found > 0)
    if (rt / 'runtime/session.py').is_file() and (rt / 'manifest.json').is_file():
        # Bundle-only mode cannot establish the state of a controller or hardware.
        print('Package hashes checked. Host integration and physical preflight remain separate.')
        return
    ctrl = rt / 'controller.py'
    if ctrl.is_file():
        src = ctrl.read_text(errors='replace')
        hits = sorted({pat for pat in FORBIDDEN if re.search(pat, src)})
        check('controller.py has no song-target add-ons (rate limiters, entry blends, tilt guards, pitch-goal softening)',
              not hits, ', '.join(hits))
        check('controller.py carries the song patch (versions, clamp-capable runtime, flight recorder)',
              'SONG_TRACE = True' in src and 'def select_song_version' in src and 'def song_preflight' in src)
        check('controller.py does not carry an older song patch', "SONG_MODEL = 'xgoduck_song_870g_v" not in src)
    else:
        check('controller.py found next to the song files', False, str(ctrl))


def stance(fb, ct=None):
    """fb: list of feedback rows (measured_deg, mcu_targets_deg, filtered_gravity, raw_acc, battery_mv, servo_errors,
    received_at_mono_s / t_mono_s). Uses the stillest >= 2 s window."""
    t = np.array([float(r.get('received_at_mono_s', r.get('t_mono_s', i * 0.01))) for i, r in enumerate(fb)])
    g = np.array([r['filtered_gravity'] for r in fb], float); q = np.array([r['measured_deg'] for r in fb], float)
    gy = np.array([r.get('filtered_gyro_rad_s', [0, 0, 0]) for r in fb], float)
    best = None
    for i0 in range(0, len(fb), 20):
        sel = (t >= t[i0]) & (t < t[i0] + 2.0)
        if sel.sum() < 150 or t[sel][-1] - t[i0] < 1.9:
            continue
        motion = float(np.abs(gy[sel]).max() + np.ptp(q[sel][:, :10], axis=0).max() / 30.0)
        if best is None or motion < best[0]:
            best = (motion, sel)
    if best is None:
        check('a still 2 s window of standing in the capture', False, 'need >= 2 s of feedback at ~100 Hz')
        return None
    sel = best[1]
    gabs = np.abs(gy[sel]).max(1)
    check('the duck stands still in the window (|gyro| p95 < 0.08, max < 0.2 rad/s, leg joints within 1 deg)',
          float(np.percentile(gabs, 95)) < 0.08 and float(gabs.max()) < 0.2 and float(np.ptp(q[sel][:, :10], axis=0).max()) < 1.0,
          f'gyro p95 {np.percentile(gabs, 95):.3f} max {gabs.max():.3f}, joint ptp {np.ptp(q[sel][:, :10], axis=0).max():.2f}')
    qm = np.median(q[sel], 0); gm = np.median(g[sel], 0); gm /= np.linalg.norm(gm)
    kin = KT.kinematic_tilt(KT.motor_deg_to_policy_rad(qm))
    pi, ri = KT.pitch_roll(gm)
    dp, dr = pi - kin['pitch'], ri - kin['roll']
    print(f'      IMU (what the policy sees): pitch {pi:+.2f} roll {ri:+.2f} deg | legs (flat feet): pitch {kin["pitch"]:+.2f} '
          f'roll {kin["roll"]:+.2f} (left {kin["left"][0]:+.2f}/{kin["left"][1]:+.2f}, right {kin["right"][0]:+.2f}/{kin["right"][1]:+.2f})')
    check(f'IMU pitch agrees with the legs (|{dp:+.2f}| <= {PITCH_TOL})', abs(dp) <= PITCH_TOL, 'recalibrate: DEPLOY.md section 4')
    check(f'IMU roll agrees with the legs (|{dr:+.2f}| <= {ROLL_TOL})', abs(dr) <= ROLL_TOL, 'recalibrate: DEPLOY.md section 4')
    check('both legs agree (feet flat, level floor; |left - right| pitch <= 4 deg)', abs(kin['spread_pitch']) <= 4.0,
          f'{kin["spread_pitch"]:+.2f}', warn_only=True)
    tg = np.array([r['mcu_targets_deg'] for r in fb], float)[sel]
    err = np.abs(np.median(tg, 0) - qm)
    for k in range(14):
        check(f'servo {MOTOR_IDS[k]} ({NAMES[k]}) holds its standing target within 6 deg', err[k] <= 6.0, f'{err[k]:.1f} deg', warn_only=k >= 10)
    rk, lk = err[MOTOR_IDS.index(23)], err[MOTOR_IDS.index(13)]
    check(f'HARDWARE: right knee (ID 23) standing error <= {RK_STAND_FAIL} deg (left knee {lk:.1f})', rk <= RK_STAND_FAIL,
          f'{rk:.1f} deg: reseat / check / swap servo 23 (12-09: 6.3 deg before, 2.3 after reseating)')
    check(f'HARDWARE: right knee (ID 23) standing error <= {RK_STAND_WARN} deg', rk <= RK_STAND_WARN, f'{rk:.1f} deg', warn_only=True)
    bat = [r.get('battery_mv') for r in fb if r.get('battery_mv')]
    if bat:
        check('battery >= 7.4 V standing', float(np.median(bat)) >= 7400, f'{np.median(bat) / 1000:.2f} V')
    se = [r for r in fb if any(r.get('servo_errors') or [])]
    check('no servo error flags', not se, f'{len(se)} rows with errors')
    dt = np.diff(t)
    check('feedback ~100 Hz (median interval <= 11 ms, max <= 120 ms)', np.median(dt) <= 0.011 and dt.max() <= 0.12,
          f'median {np.median(dt) * 1e3:.1f} ms, max {dt.max() * 1e3:.1f} ms', warn_only=True)
    if ct:
        tc = np.array([float(r.get('t_mono_s', 0.0)) for r in ct]); d = np.diff(tc); d = d[(d > 0) & (d < 1.0)]
        if len(d):
            check('control loop 50 Hz (median 20 ms, p99 <= 50 ms, max <= 120 ms; validated with 40-100 ms stalls)', abs(np.median(d) - 0.02) < 0.002 and np.percentile(d, 99) <= 0.05 and d.max() <= 0.12,
                  f'median {np.median(d) * 1e3:.1f}, p99 {np.percentile(d, 99) * 1e3:.1f}, max {d.max() * 1e3:.1f} ms', warn_only=True)
    raw = np.array([r['raw_acc'] for r in fb], float)[sel] if 'raw_acc' in fb[0] else None
    return dict(kin=kin, imu=(pi, ri), raw_acc=None if raw is None else np.median(raw, 0).tolist())


def load_test(fb):
    """Feedback rows of the load test (walk forward ~2.5 s, then stop): rail voltage and knee tracking."""
    t = np.array([float(r.get('received_at_mono_s', r.get('t_mono_s', i * 0.01))) for i, r in enumerate(fb)])
    q = np.array([r['measured_deg'] for r in fb], float); tg = np.array([r['mcu_targets_deg'] for r in fb], float)
    i23, i13 = MOTOR_IDS.index(23), MOTOR_IDS.index(13)
    moving = np.abs(np.diff(tg[:, :10], axis=0)).max(1) > 0.3
    sel = np.concatenate([[False], moving])
    check('load test: the duck walked (leg targets moved for >= 1 s)', sel.sum() >= 100, f'{sel.sum() / 100:.1f} s of motion')
    bat = np.array([r.get('battery_mv') or np.nan for r in fb], float) / 1000.0
    ok = np.isfinite(bat)
    if ok.any():
        check(f'HARDWARE: servo rail >= {LOAD_VMIN} V during the load test', np.nanmin(bat) >= LOAD_VMIN,
              f'min {np.nanmin(bat):.2f} V, median {np.nanmedian(bat):.2f} V: charge / replace the battery')
    else:
        check('load test: battery voltage in the feedback', False)
    if sel.sum() >= 50:
        e23, e13 = np.abs(tg[sel, i23] - q[sel, i23]), np.abs(tg[sel, i13] - q[sel, i13])
        check(f'HARDWARE: right knee tracking under load p95 <= {LOAD_RK_P95} deg', np.percentile(e23, 95) <= LOAD_RK_P95,
              f'p95 {np.percentile(e23, 95):.1f} (left {np.percentile(e13, 95):.1f})')
        check(f'HARDWARE: right knee tracking median <= left + {LOAD_RK_VS_LK} deg', np.median(e23) <= np.median(e13) + LOAD_RK_VS_LK,
              f'right {np.median(e23):.1f}, left {np.median(e13):.1f} deg')
    tail = t >= t[-1] - 1.0
    e_end = abs(float(np.median(tg[tail, i23] - q[tail, i23])))
    check(f'HARDWARE: right knee standing error after the walk <= {RK_STAND_FAIL} deg', e_end <= RK_STAND_FAIL, f'{e_end:.1f} deg')


def drive_walk(url, vx=0.15, walk_s=2.5, hz=10.0):
    """Walk command thread for --drive (web input source must be active)."""
    def post(tw):
        req = urllib.request.Request(url.rstrip('/') + '/api/command', data=json.dumps({'twist': tw}).encode(),
                                     headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=2) as r:
            return json.loads(r.read() or b'{}')
    def run():
        t0 = time.time()
        while time.time() - t0 < walk_s:
            post([vx, 0.0, 0.0]); time.sleep(1.0 / hz)
        for _ in range(5):
            post([0.0, 0.0, 0.0]); time.sleep(0.1)
    th = threading.Thread(target=run, daemon=True); th.start()
    return th


def corrected_calibration(old, raw_acc, kin_grav):
    """New 'offset' record: acc_offset = 9.8 * g_legs - raw so that the standing pose reads the leg tilt (gyro zero kept)."""
    new = dict(old)
    new['acc_offset_ms2'] = [float(9.8 * g - a) for g, a in zip(kin_grav, raw_acc)]
    new['note'] = 'song preflight: acc offset from the leg kinematics in the walk stance (level floor)'
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--static', default=None); ap.add_argument('--capture', default=None); ap.add_argument('--live', default=None)
    ap.add_argument('--calibration', default=None, help='current IMU calibration JSON (for --write-calibration)')
    ap.add_argument('--write-calibration', default=None)
    ap.add_argument('--load-test', action='store_true', help='with --live: 5 s hardware check while the duck walks and stops')
    ap.add_argument('--drive', action='store_true', help='with --load-test: send the walk command itself (web input source)')
    ap.add_argument('--load-capture', default=None, help='offline: a recorder export of a short walk (same checks as --load-test)')
    a = ap.parse_args()
    res = None
    if a.static:
        static(a.static)
    if a.capture:
        from capture_io import load_capture
        fb, ct, cap = load_capture(a.capture)
        ctx = cap.get('context', {})
        cal = ctx.get('imu_calibration', {})
        if cal:
            print(f'      IMU calibration: {cal.get("calibrated_at")} method {cal.get("method")}')
        res = stance(fb, ct)
    if a.live:
        with urllib.request.urlopen(a.live.rstrip('/') + '/api/song_dance/preflight', timeout=10) as r:
            d = json.loads(r.read())
        res = stance(d['feedback'], d.get('control'))
        if a.load_test:
            print('\nLOAD TEST: ' + ('walking the duck forward ~2.5 s at 0.15 m/s, then stop (keep 1 m free)' if a.drive else
                                     'walk the duck forward now for ~2.5 s (gamepad / web, ~0.15 m/s), then stop'))
            th = drive_walk(a.live) if a.drive else None
            with urllib.request.urlopen(a.live.rstrip('/') + '/api/song_dance/preflight?seconds=5', timeout=15) as r:
                d2 = json.loads(r.read())
            if th is not None:
                th.join(5)
            load_test(d2['feedback'])
    if a.load_capture:
        from capture_io import load_capture
        fbl, _ctl, _cap = load_capture(a.load_capture)
        load_test(fbl)
    if res is not None and a.write_calibration:
        old = json.loads(Path(a.calibration).read_text()) if a.calibration else {'version': 2, 'method': 'offset'}
        if res['raw_acc'] is None:
            print('cannot write a calibration: the feedback has no raw_acc')
        else:
            Path(a.write_calibration).write_text(json.dumps(corrected_calibration(old, res['raw_acc'], res['kin']['grav']), indent=2))
            print(f'wrote {a.write_calibration}: install it as the runtime IMU calibration, restart, record a new stance and run '
                  f'this check again (it must pass)')
    print(f'\n{len(fails)} FAIL, {len(warns)} WARN')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
