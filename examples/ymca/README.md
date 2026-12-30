# Y.M.C.A. for XGO Duck

This example brings a 227.184-second recording and a 50 Hz controller together on a grid of 489 beats. The robot keeps balancing as it turns its head and sways, marches in place, takes six steps forward and six back, and settles into Walk. A separate beak channel and optional light follow the 14 chants.

The target robot weighs **878 g on walking feet**, with a 251 g head and 187 g backpack including the middle plate. Use the [test report](validation/RESULTS.md) to assess fit for your build.

## Run without a robot

From the repository root on Linux with Python 3.10 or newer, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[audio]'
python examples/ymca/verify.py
python examples/ymca/test_session.py
python runtime/preflight_song.py --static examples/ymca/deploy
```

The verifier uses static feedback to run the entire control timeline on the CPU. It checks every beat, head alternation, beak and LED timing, both step windows and the end of the song. The tests cover cancellation, sensor and battery faults, and damaged packages. No hardware, GPU, mesh downloads or audio are needed for these checks.

## Add your recording

Use your own 3:47 recording of Village People's *Y.M.C.A.* with the same arrangement. See the [audio instructions](../../README.md#add-your-own-recording). Beat alignment can correct a small tempo difference or lead-in. A remix with extra bars requires a new arrangement.

```bash
duck-align --audio /path/to/ymca.mp3 --timeline examples/ymca/timeline.json --out ymca_22k_mono.wav
```

Keep the WAV local. [Connect the controller](deploy/DEPLOY_YMCA.md) only after checking the alignment and reading the hardware requirements.

## How it works

Walk uses 15 consecutive observations to balance. The song and stepping networks each receive a 668-value observation. Four smaller networks correct the two stepping sequences. Keep all seven models, reference frames, feedback corrections, joint limits and the timeline together. The single-policy training validator cannot exercise this combination.

The [choreography template](choreo.yaml) is for authoring new dances on the toolkit's 870 g training profile. The files in `deploy` already include the trained motion for the 878 g robot. No training or external mocap clips are needed to run it.
