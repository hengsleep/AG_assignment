# Exercise 2: Imitation Learning for Mobile-Robot Navigation

## Submission Deadline: December 9th, 2026 23:59

**Software:** Python >= 3.12, MuJoCo 3.17, LeRobot 0.7.0, PyTorch

---

## Overview

You will teach a differential-drive robot, the Magni, to drive to a coloured goal flag through
static clutter purely from human demonstrations, using only what the robot senses: a front RGB
camera, a planar LiDAR and its own wheel speeds, plus a natural-language instruction such as "go to
the red flag". The robot is never told where the goal is; it has to find it in the camera image.

| task | what you build | released |
|---|---|---|
| 1 | teleoperation, synchronised sensor capture and recording into a **LeRobotDataset** | now |
| 2 | dataset loading, validation, normalisation, splits and data loaders | now |
| 3 | an **Action Chunking Transformer (ACT)**, implemented from scratch | later |
| 4 | adapting a pretrained **Vision-Language-Action model** (SmolVLA) | later |

Everything in Tasks 3 and 4 is trained on the data you record in Task 1 and loaded with the pipeline
you build in Task 2, so record carefully and keep your recordings.

## Setup

```bash
python -m venv .venv                       # Python 3.12 or newer
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r requirements.txt            # MuJoCo 3.17, LeRobot 0.7.0 (+ PyTorch), NumPy, PyYAML, Matplotlib
python scripts/check_install.py            # versions, physics, camera, LeRobot datasets, viewer
```

* All commands are run from the exercise directory root.
* **macOS:** run `record_demos.py` with `mjpython` instead of `python`
  (`mjpython` is installed with the `mujoco` package).
* **Linux, CPU-only PyTorch (optional, smaller download):**
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
  before installing `requirements.txt`.
* **Headless Linux** (SSH, cluster, Docker) for everything except the interactive tool: install the
  software renderer and select it before Python starts:
  ```bash
  sudo apt install libosmesa6
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
  ```
* **Windows:** keep `num_workers: 0` in `configs/dataset.yaml` unless your loaders work with more.
  If `check_install.py` reports that MP4 video storage fails, set `use_videos: false` in
  `configs/teleop.yaml` *before* recording (PNG frames, about 2.5× larger, otherwise identical).

## The task

### Robot and episode

The Magni starts at a random pose in a walled arena with static boxes and cylinders and must reach
the **target** goal without touching anything.

| | |
|---|---|
| physics | MuJoCo, 500 Hz, wheel velocity servos of `magni.xml` |
| control rate | 20 Hz (25 physics steps per control step) = recording rate |
| action | desired body velocity `[v, w]`: `v ∈ [-0.2, 0.6]` m/s, `w ∈ [-1.5, 1.5]` rad/s (counter-clockwise = left) |
| low-level control (provided) | clip → acceleration ramp (1 m/s², 4 rad/s²) → differential-drive inverse kinematics → wheel servos |
| success | robot axle centre within 0.30 m of the **target** goal |
| failure | any contact between robot and obstacle or wall (*collision*), or the time limit (*timeout*) |
| time limit | `15 s + 3 · geodesic_distance / 0.6 m/s` |

### Goals, instructions and scenarios

A goal is a disc on the floor with a white pole and a **coloured flag** (red, green, blue or
yellow). Every episode has one target, named by its instruction, e.g. *"navigate to the blue flag"*.

Scenarios are generated from seeds (`configs/env.yaml`): `(split, index)` selects a **layout**
(arena, obstacles, goal candidates), and a **variant** number selects a start pose and target inside
that layout. The layout index is the *environment seed*.

| split | layouts | use |
|---|---|---|
| `train` | 5–7 m arenas, 4–7 obstacles, **one** goal | demonstrations |
| `train_multi` | 5.5–7.5 m arenas, 4–7 obstacles, **2–3 goals** of different colours | demonstrations - the instruction decides which goal |
| `test_id`, `test_multi`, `recovery`, `test_ood` | disjoint seeds; `test_ood` is larger and denser with thin walls | evaluation only |

The target is often **not visible from the start pose** (random heading, obstacles in between), but
the generator guarantees that it comes into sight along the shortest path at least 1.5 m before the
goal. Turning to look for it is part of the task. `python scripts/preview_scenarios.py --split
train_multi --count 12 --out maps.png` draws layouts; `--index 3 --variants 8` shows the start
variants of one layout.

### Sensors

| sensor | data (per control step) | settings in `configs/sensors.yaml` |
|---|---|---|
| front RGB camera, 12 cm ahead of the base centre, 30 cm high, tilted 10° down | `uint8 (H, W, 3)` | `width`, `height`, `fovy_deg` |
| planar LiDAR on the top plate, Gaussian noise 5 mm | `float32 (N,)` ranges in metres; no return = `max_range` | `num_beams`, `fov_deg`, `max_range` |
| wheel encoders + gyro | measured `[v, w]` | – |

Beam angles: a 360° LiDAR spaces its beams `360/N` degrees apart starting at -180° (beam `N/2`
points straight ahead); a smaller field of view spreads them from `-fov/2` to `+fov/2` inclusive
(`magni_il.sim.beam_angles`). The LiDAR sees obstacles and walls, not the goal markers.

**Choose your sensor settings before you record.** They are stored with every episode, all episodes
of a dataset must share them, and Tasks 3 and 4 recreate the sensors from your dataset. Changing
them later means recording again.

### Observations and privileged data

`MagniNavEnv.step(action)` returns a `StepResult` with

* `raw` - a `RawObservation`: `t`, `step`, `lidar`, `velocity` and `image` (rendered on first
  access), **all from the same simulation instant**. These are the only legal policy inputs.
* `privileged` - a `PrivilegedState`: pose, goal position and goal-relative position, distance,
  target index. Use it for metadata and plots, never as an input.
* `info["executed_action"]` - the command after the hardware clip.

## What is provided

```
README.md            this document
requirements.txt     dependencies
assets/magni/        magni.xml and meshes (MIT licence, see PROVENANCE.md)
configs/             env.yaml, instructions.yaml (fixed) · sensors.yaml, teleop.yaml, dataset.yaml (yours)
magni_il/
  sim/               scene builder, low-level control, LiDAR, camera, scenario generator, environment
  teleop/            viewer.py (MuJoCo viewer shell), keys.py, overlay.py, session_api.py;
                     controller.py and session.py are YOURS
  data/              schema.py (names and file layout); frames.py, instructions.py, recorder.py are YOURS
  dataset/           Task 2 - all YOURS (episodes, validate, splits, normalization, transforms, loaders)
  config.py, actions.py, paths.py, utils/
scripts/             command-line tools (below)
```

| script | purpose |
|---|---|
| `check_install.py` | verify the installation |
| `preview_scenarios.py` | draw layouts, goals and start variants of a split |
| `record_demos.py` | drive the robot and record demonstrations (Task 1) |
| `validate_dataset.py` | check a dataset with your validator (Task 2) |
| `inspect_dataset.py` | statistics, trajectory maps and example frames of a dataset |
| `make_splits.py` | training / validation split by layout (Task 2) |
| `preview_batch.py` | one batch from your loaders, with shapes, ranges and a picture |
| `export_submission.py` | check everything and build `submission.zip` |

Most tools print their options with `--help`.

## What you implement

Every function and method below raises `NotImplementedError("TODO(student): ...")` until you
implement it, and its **docstring is the specification**: inputs, outputs, shapes, edge cases and
error behaviour. Your code is checked against these specifications, so read them carefully and meet
them exactly. You may add helper functions and methods inside these files, but do not change the
existing signatures and do not rely on other files you create.

| # | file | what |
|---|---|---|
| **Task 1** | | |
| 1 | `magni_il/teleop/controller.py` | `TeleopController`: key presses → latched `[v, w]` set-point within limits |
| 2 | `magni_il/teleop/session.py` | `TeleopSession`: episode state machine, control loop, synchronised capture, recording decisions |
| 3 | `magni_il/data/frames.py` | `dataset_features` (LeRobot feature schema) and `make_frame` |
| 4 | `magni_il/data/instructions.py` | `InstructionSampler`: deterministic instruction per scenario |
| 5 | `magni_il/data/recorder.py` | `DemoRecorder`: LeRobotDataset create / resume, episodes, metadata sidecar |
| **Task 2** | | |
| 6 | `magni_il/dataset/episodes.py` | `load_episode_table`: LeRobot metadata joined with the sidecar |
| 7 | `magni_il/dataset/validate.py` | `assert_no_goal_information`, `validate_dataset` |
| 8 | `magni_il/dataset/splits.py` | `split_by_layout`, `check_no_leakage` |
| 9 | `magni_il/dataset/normalization.py` | bounds / mean-std normalisers, LiDAR and image preprocessing, `compute_stats`, `build_preprocessor` |
| 10 | `magni_il/dataset/transforms.py` | `Augmenter` (training-time augmentation) |
| 11 | `magni_il/dataset/loaders.py` | `NavChunkDataset` (ACT and VLA formats), `collate_batch`, `make_dataloaders` |
| — | `configs/sensors.yaml`, `teleop.yaml`, `dataset.yaml`, `design_notes.md` | your settings and their justification (§8.4) |

Order that works well: 1 → 3 → 4 → 5 → 2 → record a few episodes → 6 → 7 →
record the rest → 8 → 9 → 10 → 11.

## Task 1 — Teleoperation and dataset recording

### How the pieces fit together

```
keyboard ──► TeleopViewer (provided) ──Command──► TeleopSession (yours) ──[v, w]──► MagniNavEnv (provided)
                  ▲          │                     │      ▲                              │
                  │        tick()                  │      └──── RawObservation (image, LiDAR, velocity)
              status()  ◄────┘                     ├──► TeleopController (yours): key → set-point
                                                   ├──► make_frame (yours): one synchronised row
                                                   └──► DemoRecorder (yours) ──► LeRobotDataset + sidecar
```

The viewer shell owns the window, the keyboard, the drawing and the real-time pacing and calls four
methods of your session (`magni_il/teleop/session_api.py`):
`start()`, `on_command(command)` for every key, `tick()` once per control period and `status()` for
the display. Because your session never touches the viewer, you can run and check it without a
window.

* **Operator input → `[v, w]`.** The MuJoCo viewer reports key *presses* only,
  so the robot is driven with **latched set-points** (like `teleop_twist_keyboard` in ROS): every
  arrow press changes the desired `[v, w]` by one step, which stays until changed.
  `TeleopController` implements this.
* **Synchronised capture.** One dataset row pairs the observation of instant `t` with the action
  applied right after it. Take the observation *before* stepping, step with the action, then record
  `(observation_t, executed action)`.
* **Episodes.** Recording starts only on the operator's key, and ends on a key, when the goal is
  reached, or after a collision or timeout. Your session decides what is saved (see its docstring),
  and every saved episode carries its environment seed, variant, instruction, outcome, timing and
  operator.

### Recording

```bash
python scripts/record_demos.py --operator alice                       # single-goal layouts
python scripts/record_demos.py --operator bob --split train_multi     # multi-goal layouts
python scripts/record_demos.py --operator alice --start-index 40      # continue with layout 40
```

Click into the viewer window so that it has keyboard focus.

| key | action |
|---|---|
| ↑ / ↓ | forward speed set-point ± `v_step` |
| ← / → | turn-rate set-point ± `w_step` (left / right) |
| Space | stop (`v = w = 0`) |
| **6** | **start recording** |
| **7** | **stop recording and save** (outcome `stopped`; the episode goes on) |
| **8** | discard the current recording |
| 9 | same layout, new start pose (and, in `train_multi`, possibly a new target) |
| Backspace | restart the episode (same layout, same start) |
| Enter | next layout |

* Letters and the digits 0–5 are MuJoCo viewer shortcuts (e.g. `W` = wireframe);
  press a letter again to undo it.
* The top-right panel shows the scenario and the **instruction**; the image in
  the bottom-right corner is what the robot's camera records. Drive from what the
  robot sees: if you steer by information the robot never gets (e.g. a goal you
  see in the overview behind a wall), your demonstrations contain actions no
  policy can learn.
* `--speed 0.5` slows the simulation down, `--camera topdown` changes the view.
* Running the tool again with the same `--root` (default `data/magni_demos`)
  appends to the dataset; closing the window finalises it.

### What to record

* At least **120 successful episodes on `train`** over at least 60 different layouts, and at least
  **80 successful episodes on `train_multi`** over at least 40 layouts.
* Include **recoveries**: some episodes in which you start badly (facing a wall, close to an
  obstacle) and correct.
* Run `python scripts/validate_dataset.py` after every session and `python
  scripts/inspect_dataset.py` now and then (trajectory maps, action distribution, example frames).

## Task 2 — Dataset preparation and preprocessing

### Loading, inspection and validation

`load_episode_table` joins LeRobot's episode metadata with your sidecar. `validate_dataset` checks
schema, goal leaks, sensor consistency, splits, outcomes, timing (no dropped or duplicated frames),
value ranges and camera frames. Run it after every recording session:

```bash
python scripts/validate_dataset.py
python scripts/inspect_dataset.py          # writes data/magni_demos/plots/*.png
```

### Splits without leakage

* **Test** data are the evaluation splits of `configs/env.yaml`: their layouts come from seed
  streams disjoint from the recordable ones, and you never record on them.
* **Training and validation** both come from your recordings. Consecutive frames are nearly
  identical and all start poses of a layout show the same scene, so the split is made **per layout**
  (`layout_id`), stratified over `train` and `train_multi`.

```bash
python scripts/make_splits.py              # writes data/magni_demos/splits.json
```

### Preprocessing, normalisation and loading

`configs/dataset.yaml` selects the image size and normalisation, LiDAR down-sampling (min-pooling)
and normalisation, how actions and velocities are normalised, the action chunk length, augmentation
and batching. Statistics for `mean_std` normalisation must come from the **training episodes only**.
The `Preprocessor` stores everything that defines it, so Tasks 3 and 4 can apply the identical
transform at evaluation time.

Your loaders provide two formats (see `magni_il/dataset/loaders.py`):
`"act"` (normalised tensors, `K` future actions with a padding mask) for your own models, and
`"vla"` (LeRobot key names, physical units, instruction strings) for pretrained
vision-language-action policies.

```bash
python scripts/preview_batch.py            # one ACT batch: shapes, ranges, batch.png
python scripts/preview_batch.py --fmt vla
```

## Dataset format

A **LeRobotDataset v3** (`LeRobotDataset.create` / `resume`, then `add_frame`,
`save_episode`, `finalize`) plus one sidecar file. Full description:
`magni_il/data/schema.py`.

| key | dtype / shape | meaning |
|---|---|---|
| `observation.images.front` | uint8 (H, W, 3), video or image | front camera |
| `observation.lidar` | float32 (N,) | LiDAR ranges (m) |
| `observation.state` | float32 (2,) | measured `[v, w]` |
| `action` | float32 (2,) | commanded `[v, w]`, applied after the observation |
| `task` | str | instruction |

LeRobot adds `timestamp` (= `frame_index / fps`), `frame_index`, `episode_index`, `index` and
`task_index`. The sidecar `meta/magni_episodes.jsonl` holds one JSON object per episode with the
keys of `SIDECAR_REQUIRED_KEYS`: environment seed (`scenario_index`), variant, `layout_id`, the full
scenario, outcome, instruction, simulated time and (privileged) pose of every frame, sensor
settings, operator and versions.

## Constraints

* **The human is the expert.** Every demonstration must come from a group member using the keyboard.
* Record **only on the recordable splits** `train` and `train_multi`.
* **No goal information in observations.** The policy inputs are the camera image, the LiDAR scan,
  the measured velocity and the instruction. Goal coordinates, the relative goal position, the
  distance or direction to the goal and the robot pose must never become an observation, a feature,
  an input or a training target. They are available as *privileged* data for bookkeeping and plots
  only.
* Use only the `seen` instruction phrasings of `configs/instructions.yaml` for recording and
  training; the `unseen` ones are reserved for evaluation.
* Do not modify the provided infrastructure: `magni_il/sim/`, `magni_il/teleop/viewer.py`,
  `keys.py`, `overlay.py`, `session_api.py`, `magni_il/data/schema.py`, `magni_il/config.py`,
  `magni_il/actions.py`, `magni_il/paths.py`, `magni_il/utils/`, the provided scripts,
  `configs/env.yaml` and `configs/instructions.yaml`.

## Looking ahead: Tasks 3 and 4

* **ACT** (Task 3) will consume `"act"` batches: preprocessed image and LiDAR, normalised velocity,
  chunks of `K` normalised actions with padding masks, your `Preprocessor` stored in the checkpoint.
* **SmolVLA** (Task 4) will be fine-tuned with LeRobot's tools on your dataset and will consume
  `"vla"` batches; the multi-goal episodes and their instructions are what lets it learn to follow
  language.

Good data now saves you most of the trouble later.

## Troubleshooting

| symptom | fix |
|---|---|
| `requires-python` / LeRobot will not install | use Python 3.12 or newer |
| macOS: `launch_passive requires mjpython` | run `record_demos.py` with `mjpython` |
| keys do nothing | click into the viewer window; use the arrow keys |
| a letter key changed the rendering | press it again - letters are viewer shortcuts |
| Linux: `No display found` | the recording tool needs a desktop session; everything else runs headless |
| camera: `gladLoadGL error`, black images on a headless machine | `libosmesa6` + `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` (§3) |
| `Segmentation fault` with `MUJOCO_GL=osmesa` in your own script | import `magni_il` before `mujoco` |
| `DatasetMismatchError` when recording | the dataset was recorded with other sensor settings; restore them or use a new `--root` |
| `Feature mismatch in frame dictionary` from LeRobot | your frame keys or shapes differ from `dataset_features` |
| video decoding errors / slow loading on Windows | `num_workers: 0`; or record with `use_videos: false` |
| simulation slower than real time while recording | close other programs; `--speed 0.5`; a smaller camera image |
