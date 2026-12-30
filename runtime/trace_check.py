#!/usr/bin/env python3
"""Replay a local flight recording. Use --version ymca for the bundled performance."""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MOTOR_IDS = [10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33, 34]
NAMES = ['L_hip_yaw', 'L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', 'R_hip_yaw', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle',
         'neck', 'head_pitch', 'head_yaw', 'head_roll', 'mouth']
YMCA = HERE.parent / 'examples' / 'ymca'

def _manifest(version):
    if version=='ymca':
        return json.loads((YMCA/'deploy/manifest.json').read_text())
    for path in sorted(HERE.glob('song_dance_manifest_*.json'),reverse=True):
        data=json.loads(path.read_text())
        if version is None or data['song_version']==version:
            return data
    sys.exit(f'no installed manifest for version {version!r}')

def _performer(man):
    if man['song_version']=='ymca':
        sys.path.insert(0,str(YMCA))
        from deploy.runtime import load, song_dance
        song,_=load()
        return song_dance,song.perf
    import song_dance as SD
    pol = SD.SongDancePolicy()
    ok, msg = pol.load(str(HERE / man['model']), str(HERE / man['motion']))
    if not ok:
        sys.exit(f'cannot load the song policy: {msg}')
    a = float(man.get('song_alpha', 0.15)); pol.set_action_alphas(leg=a, head=a)
    return SD, SD.SongPerformer(pol, None, SD.SongScript.load(str(HERE / man['script'])))


def check_npz(path, version, tol):
    import song_trace as ST
    meta, S = ST.load(path)
    ctx = meta.get('context', {}); ver = version or ctx.get('version')
    man = _manifest(ver)
    print(f"trace {Path(path).name}: version {ctx.get('version')} model {ctx.get('model')} | checking with {man['song_version']} {man['model']}")
    if ctx.get('model') and Path(ctx['model']).name != Path(man['model']).name:
        print(f"FAIL: the trace was recorded with {ctx['model']}, the installed {man['song_version']} is {man['model']}"); return 1
    T, F, X = S.get('tick', {}), S.get('feedback', {}), S.get('sent', {})
    if not len(T.get('t', [])):
        print('FAIL: no song ticks in the trace'); return 1
    SD, perf = _performer(man)
    beg = [e for e in meta['events'] if e['event'] == 'begin']
    if beg:
        b = beg[0]; perf.pol.idle_bias_z = b['idle_bias_z']; perf.idle_gyro_bias = np.asarray(b['idle_gyro_bias']); perf._idle_grav = b['idle_grav']
        if ver == 'ymca':
            if 'walk_history' not in b:
                sys.exit('Missing initial Walk history. Cannot reproduce this recording exactly.')
            perf.pol.idle_samples.extend(b['idle_samples'])
            if b['walk_history'] is not None:
                perf.walk.hist[:]=b['walk_history']
                perf.walk.hist_empty=False
            perf.walk.prev_action[:]=b['walk_action']
            perf.walk._act_filt[:]=b['walk_filter']
        perf.begin(b['song_t'])
    else:
        if ver == 'ymca':
            sys.exit('Missing song start state')
        print('WARN: no begin event (pre-cue state unknown): small yaw-estimate differences possible'); perf.begin(float(T['song_t'][0]))
    n = len(T['t']); diff = np.zeros(n); dance = T['mode'] == 1
    for i in range(n):
        perf.pol.song_time = float(T["song_t"][i])
        tgt, info = perf.tick(list(T['in_grav'][i]), list(T['in_gyro'][i]), list(T['in_angles_deg'][i]), list(T['in_vels_deg'][i]), float(T['song_t'][i]))
        diff[i] = float(np.abs(np.asarray(tgt[:14], float) - T['target_deg'][i, :14]).max())
    if not np.isfinite(diff).all(): return 1
    bad = np.where(diff > tol)[0]
    print(f'{n} song ticks ({dance.sum()} dance), song time {T["song_t"][0]:.2f}-{T["song_t"][-1]:.2f} s: replay == recorded targets '
          f'within {tol} deg on {n - len(bad)} ticks (max {diff.max():.4f} deg)')
    rc = 0
    if len(bad):
        print(f'FAIL: {len(bad)} ticks differ from the validated runtime (first at song t = {T["song_t"][bad[0]]:.2f} s)'); rc = 1
    # (b) tick target vs the command sent after it
    if len(X.get('t', [])):
        j = np.searchsorted(X['t'], T['t'])
        ok = j < len(X['t'])
        dsent = np.full(n, np.nan)
        dsent[ok] = np.abs(X['target_deg'][j[ok], :14] - T['target_deg'][ok, :14]).max(1)
        nb = int(np.nansum(dsent > tol))
        print(f'sent commands: {len(X["t"])}; tick target == sent target within {tol} deg on {int(np.sum(dsent <= tol))} ticks, {nb} differ '
              f'(max {np.nanmax(dsent):.3f} deg)')
        if nb:
            print('FAIL: the controller changed the song targets before sending them (limiter / blend / filter?)'); rc = 1
    else:
        print('WARN: no sent-command rows in the trace')
    cm = T['clamp_mask'].astype(int)
    hits = [(MOTOR_IDS[k], int(((cm >> k) & 1).sum())) for k in range(14) if ((cm >> k) & 1).any()]
    print(f'clamp activations: {int((cm != 0).sum())} ticks' + (f' (motor: ticks) {hits}' if hits else ''))
    dt = np.diff(T['t']) * 1e3 if n > 1 else np.array([np.nan])
    print(f'control ticks: median {np.median(dt):.1f} ms, p99 {np.percentile(dt, 99):.1f}, max {dt.max():.1f}; gaps >= 60 ms: {int((dt >= 60).sum())}; '
          f'inference median {np.median(T["infer_ms"]):.2f} ms max {T["infer_ms"].max():.2f}')
    if len(F.get('t', [])):
        bat = F['battery_mv'] / 1000.0
        i23, i13 = MOTOR_IDS.index(23), MOTOR_IDS.index(13)
        e23 = F['mcu_targets_deg'][:, i23] - F['measured_deg'][:, i23]; e13 = F['mcu_targets_deg'][:, i13] - F['measured_deg'][:, i13]
        print(f'feedback rows {len(F["t"])}: rail min {np.nanmin(bat):.2f} V p5 {np.nanpercentile(bat, 5):.2f} median {np.nanmedian(bat):.2f}; '
              f'knee target - measured median right {np.median(e23):+.1f} / left {np.median(e13):+.1f} deg; servo error rows '
              f'{int((F["servo_errors"] > 0).any(1).sum())}')
    print(f"recorder: dropped {meta.get('dropped')}, errors {meta.get('recorder_errors')} {meta.get('recorder_last_error') or ''}")
    ends = [e for e in meta['events'] if e['event'] == 'song_end']
    print('song end:', ends[0].get('reason') if ends else 'not recorded')
    print('PASS: checked available body targets within tolerance.' if rc == 0 else 'FAIL')
    return rc


def check_json(path, version, tol, show=12):
    """Legacy 20 s recorder export."""
    if version=='ymca':
        sys.exit('YMCA requires a full NPZ recording')
    from capture_io import load_capture
    man = _manifest(version)
    SD, perf = _performer(man)
    pol = perf.pol
    fb, ct, cap = load_capture(path)
    seq = {int(r['seq']): i for i, r in enumerate(fb)}
    vel, v, last = [], None, None
    for r in fb:
        raw = np.asarray(r['measured_velocity_deg_s'], float); tr = float(r.get('received_at_mono_s', r.get('t_mono_s')))
        if v is None or last is None or tr - last > 0.1:
            v = raw.copy()
        else:
            va = 0.4 ** (max(0.001, min(tr - last, 0.1)) / 0.01); v = va * v + (1 - va) * raw
        vel.append(v.copy()); last = tr
    rows, started = [], False
    for r in ct:
        j = seq.get(int(r['feedback_seq'])) if r.get('feedback_seq') is not None else None
        if j is None:
            continue
        f = fb[j]; g, w = f['filtered_gravity'], f['filtered_gyro_rad_s']; st = r.get('dance_elapsed_s')
        if st is None or 'song' not in str(r.get('model') or 'song'):
            if not started:
                pol.observe_idle(g, w)
            continue
        if not started:
            pol.reset_action_filter(); started = True
        pol.song_time = float(st)
        des = np.asarray(pol.action_to_deg(pol.infer(g, w, list(f['measured_deg']), list(vel[j]))), float)
        rows.append((float(st), des, np.asarray(r['target_deg'], float)))
    if not rows:
        sys.exit('no dance ticks found in the capture')
    d = np.array([np.abs(rec[:14] - des[:14]).max() for _, des, rec in rows]); bad = np.where(d > tol)[0]
    print(f'{len(rows)} dance ticks: {len(rows) - len(bad)} match within {tol} deg, {len(bad)} differ (max {d.max():.2f} deg); '
          f'clamp hits {pol.clamp_hits}')
    for i in bad[:show]:
        st, des, rec = rows[i]; k = int(np.argmax(np.abs(rec[:14] - des[:14])))
        print(f'  t={st:7.3f} worst {NAMES[k]}: sent {rec[k]:8.3f}  policy {des[k]:8.3f}')
    print('PASS' if not len(bad) else 'FAIL: the controller does not send what the validated runtime commands.')
    return 0 if not len(bad) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace'); ap.add_argument('--version', default=None); ap.add_argument('--tol', type=float, default=0.05)
    a = ap.parse_args()
    return check_npz(a.trace, a.version, a.tol) if str(a.trace).endswith('.npz') else check_json(a.trace, a.version, a.tol)


if __name__ == '__main__':
    sys.exit(main())
