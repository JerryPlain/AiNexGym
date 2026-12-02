<div align="center">

# AiNexGym

**Teaching a 24-joint toy-sized humanoid to walk, with thousands of robots learning in parallel in Genesis**

[![CI](https://github.com/JerryPlain/AiNexGym/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/AiNexGym/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](#installation)
[![Genesis](https://img.shields.io/badge/sim-Genesis-0a7cff)](https://github.com/Genesis-Embodied-AI/Genesis)
[![PPO](https://img.shields.io/badge/RL-PPO%20(rsl--rl)-ee4c2c?logo=pytorch&logoColor=white)](https://github.com/leggedrobotics/rsl_rl)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

<img src="docs/assets/hero.gif" width="100%" alt="Sixteen AiNex humanoids walking in one Genesis scene">

<sub>Sixteen AiNex robots in one Genesis scene, all running the released policy, each with its own forward-speed
command between 0.05 and 0.25 m/s.</sub>

</div>

---

AiNexGym trains an end-to-end walking policy for the [Hiwonder AiNex](https://www.hiwonder.com/collections/all/products/ainex),
a 24-joint humanoid about 40 cm tall, with reinforcement learning in the
[Genesis](https://github.com/Genesis-Embodied-AI/Genesis) physics engine. One neural network reads the robot's
proprioception and a gait clock and drives the 12 leg joints at 100 Hz; it learns from thousands of robots
simulated side by side on one GPU. The trained policy ships with the repository, together with the scripts
that evaluate it and draw every figure on this page.

## Highlights

- **Massively parallel.** 4096 robots per scene, PPO with an asymmetric actor-critic, ready to train on one GPU.
- **Gait by design.** A 1 s gait clock, a stance schedule and a reference hip / knee swing shape an alternating,
  periodic gait; Humanoid-Gym-style rewards keep the torso level and the feet clear.
- **A trained policy included.** 1900 PPO iterations; tracks forward-speed commands from 0.05 to 0.27 m/s
  without falling in evaluation.
- **Reproducible to the bit.** Genesis and rsl-rl are pinned to the exact revisions the policy was trained with;
  the evaluation is deterministic.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Robot, observation, policy and training"></p>

## Results

<p align="center"><img src="docs/assets/gait.png" width="100%" alt="Gait analysis at 0.2 m/s"></p>

<sub><b>Gait at 0.2 m/s.</b> (a) One gait cycle from the side. (b) Hip and knee flexion of both legs: a
crouched, alternating gait. (c) Foot contacts against the stance phases planned by the gait clock: the feet
alternate cleanly, slightly ahead of the schedule. (d) Forward speed in the robot frame around the command, torso
height steady at 20 cm.</sub>

**Speed tracking.** One 10 s episode per command from standing, statistics after a 2 s start-up (the
simulation is deterministic; `scripts/evaluate.py`).

| command (m/s) | forward speed (m/s) | tracking | yaw rate (deg/s) | turn radius (m) | falls |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.05 | 0.055 | 110 % | 16.5 | 0.21 | none |
| 0.10 | 0.099 | 99 % | 22.4 | 0.27 | none |
| 0.15 | 0.145 | 97 % | 28.8 | 0.30 | none |
| 0.20 | 0.173 | 87 % | 33.9 | 0.32 | none |
| 0.25 | 0.209 | 84 % | 32.5 | 0.41 | none |
| 0.30 | — | — | — | — | after 4.4 s |

<table>
<tr>
<td width="38%"><img src="docs/assets/evaluation.png" alt="Speed tracking"></td>
<td><img src="docs/assets/training.png" alt="Training curves"></td>
</tr>
<tr>
<td><sub>(a) Measured against commanded forward speed. (b) Heading drift.</sub></td>
<td><sub>Training: (a) episode return, (b) episode length, (c) main reward terms, iterations 500 to 1900
(dashed: training resumed from a checkpoint).</sub></td>
</tr>
</table>

> [!NOTE]
> **Known limitation: the policy walks in circles.** The yaw-rate command is always zero, but its tracking
> reward, exp(-1500 w<sup>2</sup>) for a yaw rate w in rad/s, is so sharp that it gives no learning signal at
> the turning rates the policy reached, and nothing rewards holding a heading. The policy settled on a steady
> left turn of 16 to 34 deg/s: it walks in circles of 0.2 to 0.4 m radius while tracking the commanded speed
> along its path. Above about 0.27 m/s, the top of the training command range, it occasionally falls.
> A heading reward, a yaw-rate command range and terrain or push randomisation are natural next steps.

## Installation

```bash
git clone https://github.com/JerryPlain/AiNexGym.git && cd AiNexGym
conda create -n ainexgym python=3.10 -y && conda activate ainexgym    # or any Python 3.10 - 3.12 venv
pip install torch                                                       # CUDA build for training, CPU is enough to play
pip install -e ".[viz,dev]"
pytest                                                                  # 5 tests, about a minute
```

`pip` installs Genesis at the exact commit the policy was trained with, and rsl-rl 1.0.2.

## Quick start

```bash
# watch the released policy walk at 0.2 m/s (interactive viewer)
python scripts/play.py --vel 0.2

# headless: record a video (PYOPENGL_PLATFORM=egl on machines without a display)
PYOPENGL_PLATFORM=egl python scripts/play.py --vel 0.2 --record walk.mp4 --seconds 8

# measure speed tracking, heading drift and falls
python scripts/evaluate.py --vel 0.05 0.1 0.15 0.2 0.25 0.3 --out results/eval.json

# train from scratch (one GPU), then continue from a checkpoint
python scripts/train.py --num-envs 4096 --max-iterations 1000
python scripts/train.py --resume 1000 --max-iterations 900
tensorboard --logdir logs
```

<details>
<summary><b>Reproduce the figures</b></summary>

```bash
export PYOPENGL_PLATFORM=egl
python scripts/render_hero.py   --out docs/assets/hero.gif
python scripts/plot_overview.py --grid-image docs/assets/hero.png --out docs/assets/overview
python scripts/plot_gait.py     --vel 0.2 --out docs/assets/gait
python scripts/evaluate.py      --vel 0.05 0.1 0.15 0.2 0.25 0.3 --out docs/data/eval.json
python scripts/plot_evaluation.py docs/data/eval.json --out docs/assets/evaluation
python scripts/plot_training.py docs/data/training_curves.csv --out docs/assets/training
```

Every figure is a PDF (vector) plus a PNG, typeset in Computer Modern for LaTeX papers.
</details>

## How it works

| | |
|---|---|
| **Action** | 12 leg-joint position targets (rad, offset from the zero pose), PD control with k<sub>p</sub> 300, k<sub>d</sub> 20 at 100 Hz; arms and head hold a fixed pose |
| **Observation** | per frame (61): gait clock sin / cos, speed command, torso angular velocity, projected gravity, joint positions and velocities, joint error to the gait reference, stance mask, last action; 5 frames stacked (305) |
| **Critic** | the same frames plus the torso linear velocity (5 x 64), available only in simulation |
| **Commands** | forward speed in [-0.05, 0.3] m/s, resampled every 3 s |
| **Episode** | 10 s; ends early when roll or pitch exceeds 0.7 rad or the torso drops below 15 cm |
| **Policy** | ELU MLP 512-256-128 for actor and critic, PPO (rsl-rl 1.0.2), adaptive learning rate |

<details>
<summary><b>Reward terms</b> (weights in <code>src/ainexgym/config.py</code>)</summary>

| group | terms |
|---|---|
| gait | gait-reference hip / knee swing, foot contacts matching the stance schedule, foot air time, foot clearance, foot slip, foot and knee spacing |
| tracking | forward-velocity tracking, yaw-rate tracking, a speed band around the command, low vertical and roll / pitch velocity |
| posture | level torso, torso height (20 cm), hip yaw / roll near neutral |
| smoothness and safety | torso acceleration, torso collisions |

Further penalties (torques, joint velocity and acceleration, action smoothness, contact forces) are implemented
but weighted 0.
</details>

## Project layout

```
AiNexGym/
├── src/ainexgym/
│   ├── env.py              # AinexEnv: the Genesis scene, observations, terminations (rsl-rl interface)
│   ├── rewards.py          # reward terms
│   ├── config.py           # task and PPO configuration of the released policy
│   ├── policy.py           # load a checkpoint as an inference policy
│   ├── render.py           # headless cameras
│   ├── viz.py              # figure style
│   └── assets/             # AiNex URDF and meshes
├── scripts/                # train, play, evaluate, figures
├── checkpoints/ainex_walk/ # the released policy (model_1900.pt)
├── docs/                   # figures and the data behind them
└── tests/
```

## License

Apache 2.0, see [LICENSE](LICENSE). The AiNex robot description comes from
[Hiwonder/ainex](https://github.com/Hiwonder/ainex) (BSD) and the reward terms are adapted from
[Humanoid-Gym](https://github.com/roboterax/humanoid-gym) (BSD 3-Clause); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
