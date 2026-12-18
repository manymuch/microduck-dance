"""Trunk tilt implied by the leg joint angles when both soles stand flat on a level floor (pure numpy; no MuJoCo).

Used by preflight_song.py to check the IMU calibration: on a level floor, with the duck standing still (feet flat), the IMU
gravity (ImuFilter.grav = what the song policy sees) must agree with the leg kinematics within a few degrees. The chain
rotations (body quaternions, hinge axes = local z, sole normal of each foot collision mesh) are taken from the 870 g model
(robot_walk_backlash.xml, MuJoCo); the encoder reads servo + backlash = the link angle, as in training.
Policy joint order: left hip yaw/roll/pitch, knee, ankle, neck, head pitch/yaw/roll, right hip yaw/roll/pitch, knee, ankle.
"""
import math

import numpy as np

CHAINS = {
    'left': dict(links=((-2.597341033e-06, 0.7071052812, -0.7071082812, 2.597351033e-06), (0.499998, 0.5, -0.5, 0.500002), (0.6172779593, -0.6172799593, 0.3449149772, 0.3449159772), (-3.206581001e-06, 0.8729642724, -0.4877841522, 1.791730559e-06), (-3.67321e-06, -1, 0, 0)), geom_quat=(0.6849767057, 0.7255692804, -0.01237242993, 0.06483097269), sole_normal=(-0.9968142638, 0.01991550443, -0.07723144585)),
    'right': dict(links=((-2.597341033e-06, 0.7071052812, -0.7071082812, 2.597351033e-06), (0.499998, 0.5, 0.5, -0.500002), (-0.3449190712, 0.3449130712, -0.6172811274, -0.6172761274), (-3.206581001e-06, 0.8729642724, 0.4877841522, -1.791730559e-06), (-3.67321e-06, -1, 0, 0)), geom_quat=(0.7256109137, 0.684933776, -0.06482136136, 0.01235781001), sole_normal=(-0.9968145391, 0.01988444457, 0.07723589498)),
}
IMU_SITE_QUAT = (1, 0, 0, 0)
LEG_JOINTS = {'left': (0, 1, 2, 3, 4), 'right': (9, 10, 11, 12, 13)}  # policy-order indices
MOTOR_IDS = (10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33, 34)
POLICY_IDS = (10, 11, 12, 13, 14, 30, 31, 32, 33, 20, 21, 22, 23, 24)


def _qmat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def gravity_from_leg(q_policy_rad, side):
    """Unit gravity direction in the IMU frame (like ImuFilter.grav) if this leg's sole is flat on a level floor."""
    c = CHAINS[side]
    R = np.eye(3)
    for quat, j in zip(c['links'], LEG_JOINTS[side]):
        R = R @ _qmat(quat) @ _rz(float(q_policy_rad[j]))
    n_trunk = R @ _qmat(c['geom_quat']) @ np.asarray(c['sole_normal'], float)
    g_trunk = -n_trunk / np.linalg.norm(n_trunk)
    return _qmat(IMU_SITE_QUAT).T @ g_trunk


def pitch_roll(g):
    gx, gy, gz = (float(v) for v in g)
    return math.degrees(math.atan2(gx, math.hypot(gy, gz))), math.degrees(math.atan2(-gy, -gz))


def kinematic_tilt(q_policy_rad):
    """dict(pitch, roll: both legs averaged; left / right per leg; spread: left-right pitch difference) in degrees."""
    gl, gr = gravity_from_leg(q_policy_rad, 'left'), gravity_from_leg(q_policy_rad, 'right')
    g = gl + gr; g /= np.linalg.norm(g)
    p, r = pitch_roll(g); pl, rl = pitch_roll(gl); pr, rr = pitch_roll(gr)
    return dict(pitch=p, roll=r, left=(pl, rl), right=(pr, rr), spread_pitch=pl - pr, spread_roll=rl - rr, grav=g.tolist())


def motor_deg_to_policy_rad(angles_deg_motor_order):
    a = list(angles_deg_motor_order)
    return np.radians([a[MOTOR_IDS.index(i)] for i in POLICY_IDS])
