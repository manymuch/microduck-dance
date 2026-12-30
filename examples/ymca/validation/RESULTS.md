# XGO Duck motion validation

## Physical evidence

The underlying body controller completed **one unassisted 228.176 s run** on smooth indoor stone or tile with the 878 g walking-foot robot. The recording contained 11,330 commands at an average 49.69 Hz. The longest gap was 56.96 ms and the minimum reported voltage was 7.3 V. Five isolated encoder flags cleared without a sustained alarm. The operator reported good stability and modest hip or neck movement.

That run used the same beat grid. The public YMCA beak and light schedule was checked offline. A single run cannot establish a success rate. The robot had no external position or foot-force measurement to verify exact travel.

## Controller comparison

With identical initialization and the same 11,330 recorded sensor inputs, the packaged and reference implementations returned identical commands on all 14 body joints. The acceptance limit was 0.00001 degrees. Motor 34 intentionally follows the YMCA cue sheet.

A separate cold replay against the original **sent** commands differed by up to 4.26° near startup. The original recording lacked the initial Walk history. The packaged recorder now includes this state. A synthetic warm-start replay matched every body target over 11,409 ticks. This checks reproducibility with known initial state.

## Closed-loop simulation

[All 144 trials](simulation_results.csv) ran the packaged controller in a desktop MuJoCo simulator with BAM actuators, six mass layouts totaling 878 g, two encoder configurations and three surface models. Each cell shows completed runs / strict passes / trials.

| Condition | Smooth stone | Cement | Yoga mat |
|---|---:|---:|---:|
| Nominal | 12 / 12 / 12 | 12 / 12 / 12 | 12 / 12 / 12 |
| With pushes | 12 / 10 / 12 | 12 / 12 / 12 | 12 / 11 / 12 |
| Matched to the recorded opening | 24 / 23 / 24 | 24 / 23 / 24 | 23 / 17 / 24 |

Completion requires survival through the return to Walk with no protection stop or missed specialist handoff. Strict passes also require all 24 alternating steps, foot clearance, opposite-foot support, beat timing within 80 ms, travel direction, displacement and no extra steps. The matched group used the first 20 seconds of real posture and measured timing. It is a separate diagnostic set. Its one failure occurred during marching at **63.63 s** on the mat. Blank step counts indicate an interrupted run.

The surface properties are approximations. These are desktop results, not hardware reliability estimates. The included verifier runs without a physics engine and checks signals only. The historical simulation harness and private sensor recordings are excluded.
