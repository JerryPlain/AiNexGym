<div align="center">

# AiNexGym

**Teaching a 40 cm humanoid to walk with reinforcement learning in Genesis, and finding out why the first policy walked in circles**

[![CI](https://github.com/JerryPlain/AiNexGym/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/AiNexGym/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](#installation)
[![Genesis](https://img.shields.io/badge/sim-Genesis-0a7cff)](https://github.com/Genesis-Embodied-AI/Genesis)
[![PPO](https://img.shields.io/badge/RL-PPO%20(rsl--rl)-ee4c2c?logo=pytorch&logoColor=white)](https://github.com/leggedrobotics/rsl_rl)
[![Demo](https://img.shields.io/badge/demo-interactive%20page-66ccee)](https://jerryplain.github.io/AiNexGym/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

<a href="https://jerryplain.github.io/AiNexGym/"><img src="docs/assets/trailer.gif" width="100%" alt="AiNexGym trailer: 100 robots in Genesis, then one robot walking, turning, recovering from a push and standing"></a>

<sub>100 robots run the v2 policy in one Genesis scene; the camera flies down to one of them as it walks, turns,
takes a sideways push (slow motion) and stops. <a href="https://jerryplain.github.io/AiNexGym/">Full-resolution
video</a> &middot; rendered by <code>scripts/render_trailer.py</code>.</sub>

**[Interactive demo](https://jerryplain.github.io/AiNexGym/)** &nbsp;·&nbsp; [v1 against v2](#main-experiment-v1-against-v2) &nbsp;·&nbsp; [Ablations](#ablation-study-what-each-fix-is-worth) &nbsp;·&nbsp; [What changed](#what-changed-from-v1-to-v2) &nbsp;·&nbsp; [Installation](#installation)

</div>

---

AiNexGym trains an end-to-end walking policy for the [Hiwonder AiNex](https://www.hiwonder.com/collections/all/products/ainex),
a 24-joint humanoid about 40 cm tall, in the [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) physics
engine. One network reads the robot's proprioception and a gait clock and drives the 12 leg joints at 100 Hz;
it learns from thousands of robots simulated side by side on one GPU.

The repository holds two policies. **v1**, the first release, tracks forward speed but walks in circles,
bends its knees backwards and falls on low friction. **v2** is retrained after fixing the ten problems behind
this. Both ship with the repository, and a controlled comparison and an ablation study measure what each fix
is worth.

<table>
<tr>
<td align="center" width="33%"><img src="docs/demo/clips/walk.gif" width="100%" alt="Walk"><br><sub>walk straight, heading held</sub></td>
<td align="center" width="33%"><img src="docs/demo/clips/turn_left.gif" width="100%" alt="Turn left"><br><sub>turn left at 0.4 rad/s</sub></td>
<td align="center" width="33%"><img src="docs/demo/clips/turn_right.gif" width="100%" alt="Turn right"><br><sub>turn right at 0.4 rad/s</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/demo/clips/push.gif" width="100%" alt="Push recovery"><br><sub>pushed sideways at 2 s and 4 s</sub></td>
<td align="center"><img src="docs/demo/clips/stand.gif" width="100%" alt="Stand"><br><sub>stand on a zero command</sub></td>
<td align="center"><a href="https://jerryplain.github.io/AiNexGym/"><b>Interactive demo &rarr;</b></a><br><sub>switch behaviours with the keyboard,<br>replay the v1 / v2 paths, explore the push test</sub></td>
</tr>
</table>

## Main experiment: v1 against v2

Both policies run the same tests, each in the simulator it was trained in, with domain randomisation off:
disturbances come only from the tests. v2 is the mean of three training seeds.

<p align="center"><img src="docs/demo/clips/v1_vs_v2.gif" width="85%" alt="v1 and v2 asked to walk straight"></p>

<p align="center"><img src="docs/assets/compare_main.png" width="100%" alt="Straight walking paths and fall rates of v1 and v2"></p>

<sub>(a) 20 s of walking at 0.15 m/s with the same outer heading loop for both (v2: three seeds). (b)-(c) Share of
16 robots that fall in 10 s of walking, pushed at 3 s and 6 s, for every push speed and ground friction.</sub>

| test | v1 | v2 |
|---|:---:|:---:|
| heading error after 20 s straight walk (deg) &darr; | 122.5 | **2.1 &plusmn; 1.4** |
| sideways drift after 20 s (m) &darr; | 0.40 | **0.17 &plusmn; 0.09** |
| distance walked in 20 s (m), 3 m asked &uarr; | -0.27 | **2.68 &plusmn; 0.02** |
| forward-speed error, 0.05-0.25 m/s (%) &darr; | **8.5** | 13.5 &plusmn; 0.8 |
| turn-rate tracking at &plusmn;0.4 rad/s (%) &uarr; | -3 | **76 &plusmn; 3** |
| falls under pushes and low friction (%) &darr; | 56 | **0** |
| knee ahead of the hip-ankle line (mm) &uarr; | -42 | **+41** |
| leg torque at its limit (%) &darr; | 57 | **10 &plusmn; 1** |
| actions beyond the clip (%) &darr; | 89 | **0** |
| cost of transport &darr; | 15.7 | **5.8 &plusmn; 0.4** |
| peak foot impact (body weights) &darr; | **2.7** | 4.6 &plusmn; 2.0 |
| foot contacts matching the gait clock (%) &uarr; | 75 | **93** |

**What this says.** v2 walks where it is told: it holds a heading over 20 s, turns on command and does not fall
under any push and friction tested, while v1 circles back behind its start, ignores turn commands and falls on
every low-friction floor. v2 also walks on forward-bending knees, with a sixth of v1's torque saturation and a
third of its energy per metre. Two numbers get worse: v2 tracks the commanded speed less precisely (13.5 % against
8.5 %), and it lands harder.

## Ablation study: what each fix is worth

Each ablation is v2 retrained with one group of fixes switched back to v1 (three seeds each, same tests).

| variant | heading error<br>(deg) &darr; | speed error<br>(%) &darr; | turn tracking<br>(%) &uarr; | falls<br>(%) &darr; | knee ahead<br>(mm) &uarr; | torque at<br>limit (%) &darr; | cost of<br>transport &darr; |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **v2** (all fixes) | 2.1&nbsp;&plusmn;&nbsp;1.4 | 13.5&nbsp;&plusmn;&nbsp;0.8 | 76&nbsp;&plusmn;&nbsp;3 | 0 | +41 | 10&nbsp;&plusmn;&nbsp;1 | 5.8&nbsp;&plusmn;&nbsp;0.4 |
| &minus; physics fixes (1-3) | 1.6&nbsp;&plusmn;&nbsp;0.3 | 33.8&nbsp;&plusmn;&nbsp;6.8 | 40&nbsp;&plusmn;&nbsp;3 | 14&nbsp;&plusmn;&nbsp;4 | +41 | 60&nbsp;&plusmn;&nbsp;1 | 17.0&nbsp;&plusmn;&nbsp;1.3 |
| &minus; reward / command fixes (4-7) | 65.2&nbsp;&plusmn;&nbsp;53.1 | 37.2&nbsp;&plusmn;&nbsp;4.9<sup>*</sup> | 3&nbsp;&plusmn;&nbsp;9 | 4&nbsp;&plusmn;&nbsp;1 | +25&nbsp;&plusmn;&nbsp;8 | 39&nbsp;&plusmn;&nbsp;4 | 8.1&nbsp;&plusmn;&nbsp;0.4 |
| &minus; heading control (5) | 14.6&nbsp;&plusmn;&nbsp;6.3 | 9.1&nbsp;&plusmn;&nbsp;0.7 | 0 | 0&nbsp;&plusmn;&nbsp;1 | +41 | 10&nbsp;&plusmn;&nbsp;1 | 5.6&nbsp;&plusmn;&nbsp;0.2 |
| &minus; randomisation (8) | 1.6&nbsp;&plusmn;&nbsp;0.8 | 10.7&nbsp;&plusmn;&nbsp;1.5 | 85&nbsp;&plusmn;&nbsp;5 | 13&nbsp;&plusmn;&nbsp;5 | +41 | 13 | 6.3&nbsp;&plusmn;&nbsp;0.2 |

<sub><sup>*</sup> one of the three seeds fell during the speed test and is left out of this mean.</sub>

<p align="center"><img src="docs/assets/compare_ablation.png" width="100%" alt="Ablation scorecard, paths and fall rates"></p>

<sub>(a)-(d) One bar per variant, one dot per seed; a run that falls during a test counts as 100 % speed error.
(e) Straight-walking paths of every seed. (f)-(g) Fall rates of the two variants that fall.</sub>

- **Physics fixes (1-3)** carry the actuation: without them the torque sits at its limit 60 % of the time, the
  speed error more than doubles, turn tracking halves, the walk costs three times the energy and the robot
  falls on low friction.
- **Reward and command fixes (4-7)** carry the control: without them the policy cannot turn (3 %) and loses its
  heading (by 14&deg;, 43&deg; and 138&deg; over the three seeds).
- **Heading control (5)** keeps the walk straight: without it the heading drifts by 15&deg; in 20 s and turning is
  lost, while forward speed is tracked slightly better.
- **Domain randomisation (8)** survives the pushes: without it 13 % of the robots fall, mostly on the strongest
  pushes, although tracking on a clean floor is a little better.

## What changed from v1 to v2

| # | v1 problem | v2 fix | evidence |
|:---:|---|---|---|
| 1 | Collision hulls inside the hip overlapped at rest: thousands of newtons of fake force on a 2.3 kg robot | internal collisions removed, flat box feet | physics ablation |
| 2 | Every joint could turn &plusmn;120&deg;, so v1 learned to walk on backward-bending knees | anatomical joint limits | knee -42 &rarr; +41 mm |
| 3 | k<sub>p</sub> 300 on a 6 N&middot;m motor: the torque saturated 58 % of the time | explicit PD, k<sub>p</sub> 30, k<sub>d</sub> 1, 4 N&middot;m, 200 Hz physics | torque at limit 57 &rarr; 10 % |
| 4 | The yaw tracking reward exp(-1500 &omega;<sup>2</sup>) gave no signal beyond 2&deg;/s of turning | Gaussian tracking kernels scaled to the robot | reward ablation |
| 5 | v1 never saw a turn command and ignored any | yaw-rate commands up to &plusmn;0.5 rad/s and a heading-hold mode | heading ablation |
| 6 | A straight-leg default against a 20 cm height target forced v1 to invent a crouch | a bent, flat-foot default stance | reward ablation |
| 7 | Gait terms were 5 % of the reward, and the gait reference was violated throughout | rebalanced gait reference, ankle included | contacts on the clock 75 &rarr; 93 % |
| 8 | No domain randomisation | random friction, mass, motor strength and latency, sensor noise, pushes | randomisation ablation |
| 9 | Resetting one robot cleared every robot's history and kept stale frames | per-robot resets, unit-tested | always on |
| 10 | Training resumed and patched by hand; the action noise grew from 2.5 to 5.9 | one configuration from scratch, three seeds, bounded actions | always on |

**Takeaway.** Most of v1's problems had nothing to do with the learning algorithm: they sat in the robot model,
the actuator model and how the task was posed. Fixing those (1-7) is what turns speed tracking into walking;
domain randomisation (8) is what makes the walk survive a push.

## Installation

```bash
git clone https://github.com/JerryPlain/AiNexGym.git && cd AiNexGym
conda create -n ainexgym python=3.10 -y          # or any Python 3.10 - 3.12 venv
conda activate ainexgym
pip install torch                                 # CUDA build to train, CPU is enough to play
pip install -e ".[viz,dev]"
pytest                                            # about a minute
```

`pip` installs Genesis at the exact commit the policies were trained with, and rsl-rl 1.0.2.

## Quick start

```bash
# watch v2 walk at 0.15 m/s (interactive viewer); --variant v1 for the original policy
python scripts/play.py --vel 0.15

# drive it from the keyboard: W / S faster / slower, A / D turn, space stop
python scripts/teleop.py

# headless: record a video (PYOPENGL_PLATFORM=egl on machines without a display)
PYOPENGL_PLATFORM=egl python scripts/play.py --vel 0.15 --record walk.mp4 --seconds 8

# train v2 from scratch on one GPU (about 4 h on an A100), or an ablation
python scripts/train.py --variant v2 --seed 1
python scripts/train.py --variant v2-physics --seed 1
```

<details>
<summary><b>Reproduce the comparison and the figures</b></summary>

```bash
export PYOPENGL_PLATFORM=egl
python scripts/compare.py --device cuda:0 --policy v1=v1:checkpoints/ainex_walk/model_1900.pt \
    --policy v2/s1=v2:logs/v2_s1/model_3000.pt --out docs/data/compare.json    # add every seed and ablation
python scripts/compare_tables.py docs/data/compare.json                         # the tables above
python scripts/plot_compare.py docs/data/compare.json --out docs/assets
python scripts/render_demos.py --variant v2 --checkpoint checkpoints/ainex_walk_v2/model.pt \
    --v1-checkpoint checkpoints/ainex_walk/model_1900.pt --out docs/demo/clips
python scripts/build_demo_data.py docs/data/compare.json --out docs/demo/data.json
python scripts/render_hero.py --variant v2 --out docs/assets/hero.gif
python scripts/render_trailer.py --device cuda:0 --out docs/assets/trailer     # GPU: shadows
```

Every figure is a PDF (vector) plus a PNG, typeset in Computer Modern for LaTeX papers.
</details>

## How it works (v2)

| | |
|---|---|
| **Action** | 12 leg-joint position offsets (scale 0.25 rad, clipped at 4) around a bent default stance; explicit PD in torque mode, k<sub>p</sub> 30, k<sub>d</sub> 1, &plusmn;4 N&middot;m, physics at 200 Hz, control at 100 Hz; arms and head hold a fixed pose |
| **Observation** | per frame (61): gait clock, command, torso angular velocity, projected gravity, joint positions and velocities, joint error to the gait reference, stance mask, last action; 5 frames stacked |
| **Critic** | the same frames plus the torso linear velocity, the randomised parameters, foot contacts and heights and the last push (76 per frame), available only in simulation |
| **Commands** | forward speed in [-0.1, 0.25] m/s, sideways in [-0.05, 0.05] m/s, yaw rate in [-0.5, 0.5] rad/s; half the robots hold a heading instead, 10 % stand |
| **Randomisation** | ground friction 0.3-1.2, torso mass -0.2 to +0.3 kg, PD gains &plusmn;20 %, motor strength &plusmn;15 %, a one-step latency for half the robots, a 0.3 m/s push every 4 s, sensor noise |
| **Episode** | 10 s; ends early when the torso tips over or drops too low |
| **Policy** | ELU MLP 512-256-128 for actor and critic, PPO (rsl-rl 1.0.2), 4096 robots, 3000 iterations |

<details>
<summary><b>The v1 release (kept as the baseline)</b></summary>

`checkpoints/ainex_walk/model_1900.pt` is the original policy: k<sub>p</sub> 300 position control, a straight-leg
default, forward-speed commands only and no randomisation, trained in two resumed runs. The figures below
describe it; `--variant v1` reproduces its simulator exactly.

<p align="center"><img src="docs/assets/gait.png" width="100%" alt="v1 gait at 0.2 m/s"></p>
<p align="center"><img src="docs/assets/evaluation.png" width="45%" alt="v1 speed tracking">&nbsp;<img src="docs/assets/training.png" width="52%" alt="v1 training curves"></p>
</details>

## Project layout

```
AiNexGym/
├── src/ainexgym/
│   ├── env.py              # AinexEnv: scene, observations, randomisation
│   ├── rewards.py          # reward terms (v1 and v2 designs)
│   ├── config.py           # v1, v2 and the ablations, PPO settings
│   ├── policy.py           # load a checkpoint as an inference policy
│   ├── render.py           # headless cameras
│   ├── viz.py              # figure style
│   └── assets/             # the AiNex model (v1) and its cleaned v2 version, meshes
├── scripts/                # train, play, teleop, evaluate, compare, figures, demos
├── checkpoints/            # ainex_walk (v1) and ainex_walk_v2 (v2) policies
├── docs/                   # figures, comparison data and the interactive page
└── tests/
```

## License

Apache 2.0, see [LICENSE](LICENSE). The AiNex robot description comes from
[Hiwonder/ainex](https://github.com/Hiwonder/ainex) (BSD) and the reward terms are adapted from
[Humanoid-Gym](https://github.com/roboterax/humanoid-gym) (BSD 3-Clause); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
