<div align="center">

# AiNexGym

**Reinforcement Learning for Robust and Steerable Humanoid Walking**

[![CI](https://github.com/JerryPlain/AiNexGym/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/AiNexGym/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](#installation)
[![Genesis](https://img.shields.io/badge/sim-Genesis-0a7cff)](https://github.com/Genesis-Embodied-AI/Genesis)
[![PPO](https://img.shields.io/badge/RL-PPO%20(rsl--rl)-ee4c2c?logo=pytorch&logoColor=white)](https://github.com/leggedrobotics/rsl_rl)
[![Demo](https://img.shields.io/badge/demo-interactive%20page-66ccee)](https://jerryplain.github.io/AiNexGym/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

<a href="https://jerryplain.github.io/AiNexGym/"><img src="docs/assets/trailer.gif" width="100%" alt="AiNexGym trailer: 100 robots in Genesis, then one robot walking, turning, recovering from a push and standing"></a>

<sub>100 robots run the same policy in one Genesis scene; the camera dives down to one of them as it walks, turns,
takes a sideways push (2&times; slow motion) and stops. <a href="docs/assets/trailer.mp4">Full-resolution
video</a> &middot; rendered by <code>scripts/render_trailer.py</code>.</sub>

**[Interactive demo](https://jerryplain.github.io/AiNexGym/)** &nbsp;·&nbsp; **[Explained video](https://jerryplain.github.io/AiNexGym/#video)** &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Design choices](#what-each-design-choice-is-worth) &nbsp;·&nbsp; [Sim-to-sim transfer](#sim-to-sim-transfer-the-same-policies-in-mujoco) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Installation](#installation) &nbsp;·&nbsp; [Quick start](#quick-start)

</div>

---

**Why.** A humanoid of 40 cm tips over easily. Floors differ, motors are not exact, and nobody can write a rule for
every bump, so the walk has to be learned, and it is learned in simulation, where falling costs nothing. But a
simulator teaches only what is put into it. Leave one thing out and the robot still walks, only that it ignores a
turn command, drives its motors at their limit all the time, or falls when it is pushed.

**What.** AiNexGym trains a walking policy that has none of these faults and measures which design choice prevents
which of them. One network reads the joints, the tilt of the body, the command and a gait clock, and drives the 12
leg joints of the [Hiwonder AiNex](https://www.hiwonder.com/collections/all/products/ainex) 100 times a second. It
learns with PPO from 4096 robots simulated side by side in
[Genesis](https://github.com/Genesis-Embodied-AI/Genesis) on one GPU, in about four hours.

- **Steerable.** It follows a forward speed and a turn rate, stands still on a zero command, and ends a 20 s walk
  within about 2&deg; of the heading it was given.
- **Robust.** No falls in 1200 test walks (400 for each of three training seeds), with pushes of up to 0.4 m/s on
  floors from slippery (friction 0.3) to grippy (1.2).
- **Explained.** Each group of design choices is taken out and the policy trained again, with three seeds, to
  measure what that choice is worth.
- **Checked by sim-to-sim transfer.** All these policies take the same tests in [MuJoCo](https://mujoco.org), a
  simulator none of them was trained in. The policy does not fall there either, and every design choice keeps its worth.
- **Playable.** The trained network runs live, in your browser, in the
  [interactive demo](https://jerryplain.github.io/AiNexGym/).

<table>
<tr>
<td align="center" width="33%"><img src="docs/demo/clips/walk.gif" width="100%" alt="Walk"><br><sub>walk straight, heading held</sub></td>
<td align="center" width="33%"><img src="docs/demo/clips/turn_left.gif" width="100%" alt="Turn left"><br><sub>turn left at 0.4 rad/s</sub></td>
<td align="center" width="33%"><img src="docs/demo/clips/turn_right.gif" width="100%" alt="Turn right"><br><sub>turn right at 0.4 rad/s</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/demo/clips/push.gif" width="100%" alt="Push recovery"><br><sub>pushed sideways at 2 s and 4 s</sub></td>
<td align="center"><img src="docs/demo/clips/stand.gif" width="100%" alt="Stand"><br><sub>stand on a zero command</sub></td>
<td align="center"><a href="https://jerryplain.github.io/AiNexGym/"><b>Interactive demo &rarr;</b></a><br><sub>drive it, push it, ice the floor:<br>the policy runs live in your browser</sub></td>
</tr>
</table>

## Results

The policy is trained with three seeds, and every number is the mean over them. The tests run in Genesis without
randomisation, so the only disturbances are the ones named in the table.

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Straight walking, speed tracking, turn-rate tracking and falls"></p>

<sub>(a) Top view of 20 s of walking at 0.15 m/s, one line per seed. (b)-(c) Speed and turn rate asked against
measured, one dot per seed. (d) Share of robots that fall in 10 s of walking when pushed at 3 s and 6 s, for every
push speed and ground friction (16 robots per cell and seed).</sub>

| | test | result |
|---|---|:---:|
| **Steering** | heading error after 20 s of walking straight | 2.1 &plusmn; 1.4&deg; |
| | sideways drift after 20 s | 0.17 &plusmn; 0.09 m |
| | distance walked in 20 s, 3 m asked | 2.68 &plusmn; 0.02 m |
| | forward-speed error, 0.05-0.25 m/s | 13.5 &plusmn; 0.8 % |
| | turn rate reached, &plusmn;0.4 rad/s asked | 76 &plusmn; 3 % |
| **Robustness** | falls under pushes and low friction | 0 % |
| **Gait** | foot contacts that match the gait clock | 93 % |
| | knee ahead of the hip-ankle line (a knee that bends forward) | +41 mm |
| | peak foot impact | 4.6 &plusmn; 2.0 body weights |
| **Effort** | time a leg motor spends at its torque limit | 11 &plusmn; 1 % |
| | cost of transport | 5.7 &plusmn; 0.3 |

**Where there is room.** The robot walks slower than asked at every speed and turns at three quarters of the rate
asked, so an outer loop has to close the last gap, as the heading loop does in the straight walk. It also lands
hard, and by how much depends on the seed.

## What each design choice is worth

The walk rests on six groups of design choices. The table gives each in one line; the
[design notes](docs/design-notes.md) explain them with the formulas and measurements behind them.

| | group | choice | what it is for |
|:---:|---|---|---|
| A | [robot model](docs/design-notes.md#a-robot-model-simulate-the-robot-that-exists) | no contact between parts hidden inside the hip; joint limits like a human leg | at rest only the feet touch anything, and knees bend forward |
| B | [motors](docs/design-notes.md#b-actuator-a-joint-is-a-spring-not-a-switch) | a soft PD law, linear up to 7.6&deg; of error | a joint acts as a spring, not as an on-off switch |
| C | [rewards](docs/design-notes.md#c-reward-every-term-must-have-a-slope) | tracking rewards as wide as the commands, a bent default stance, weighted gait terms | every term has a slope to climb wherever the policy is |
| D | [commands](docs/design-notes.md#d-commands-the-policy-only-learns-inputs-that-vary) | random turn rates; half the robots hold a heading | the policy learns what a turn command means |
| E | [randomisation](docs/design-notes.md#e-robustness-train-on-every-robot-and-floor-it-may-meet) | random friction, mass, motors, latency, sensor noise and pushes | the walk survives a push and a slippery floor |
| F | [training](docs/design-notes.md#f-training-pipeline-the-learner-must-see-correct-data) | clean resets for each robot, actions kept inside their range | the learner sees correct data |

To see what they are worth, the policy is trained again without one group at a time, with a plainer setting in its
place (three seeds each, same tests). Group F stays on in every variant.

| trained | heading error<br>(deg) &darr; | speed error<br>(%) &darr; | turn rate<br>reached (%) &uarr; | falls<br>(%) &darr; | torque at<br>limit (%) &darr; | cost of<br>transport &darr; |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **with the full design** | 2.1&nbsp;&plusmn;&nbsp;1.4 | 13.5&nbsp;&plusmn;&nbsp;0.8 | 76&nbsp;&plusmn;&nbsp;3 | 0 | 11&nbsp;&plusmn;&nbsp;1 | 5.7&nbsp;&plusmn;&nbsp;0.3 |
| without robot and motor model (A, B) | 1.6&nbsp;&plusmn;&nbsp;0.3<sup>1</sup> | 33.8&nbsp;&plusmn;&nbsp;6.8 | 40&nbsp;&plusmn;&nbsp;3 | 0.2&nbsp;&plusmn;&nbsp;0.2 | 92 | 17.4&nbsp;&plusmn;&nbsp;0.8 |
| without reward and command design (C, D) | 65.2&nbsp;&plusmn;&nbsp;53.1 | 37.2&nbsp;&plusmn;&nbsp;4.9<sup>2</sup> | 3&nbsp;&plusmn;&nbsp;9 | 4.5&nbsp;&plusmn;&nbsp;1.3 | 92&nbsp;&plusmn;&nbsp;1 | 9.5&nbsp;&plusmn;&nbsp;0.4 |
| without turn commands and heading (D) | 14.6&nbsp;&plusmn;&nbsp;6.3 | 9.1&nbsp;&plusmn;&nbsp;0.7 | 0 | 0.5&nbsp;&plusmn;&nbsp;0.7 | 12&nbsp;&plusmn;&nbsp;2 | 5.5&nbsp;&plusmn;&nbsp;0.2 |
| without randomisation (E) | 1.6&nbsp;&plusmn;&nbsp;0.8 | 10.7&nbsp;&plusmn;&nbsp;1.5 | 85&nbsp;&plusmn;&nbsp;5 | 12.8&nbsp;&plusmn;&nbsp;4.9 | 14&nbsp;&plusmn;&nbsp;1 | 6.1&nbsp;&plusmn;&nbsp;0.1 |

<sub><sup>1</sup> this number is luck, see [the transfer to MuJoCo](#sim-to-sim-transfer-the-same-policies-in-mujoco).
<sup>2</sup> one of the three seeds fell during the speed test and is left out of this mean.</sub>

<p align="center"><img src="docs/assets/compare_ablation.png" width="100%" alt="Ablation scorecard, paths and fall rates"></p>

<sub>(a)-(d) One bar per variant, one dot per seed; a run that falls during a test counts as 100 % speed error.
(e) Straight-walking paths of every seed. (f)-(g) Fall rates of the two variants that fall most.</sub>

- **The robot and motor model** makes the motors usable. Without it they push at their torque limit 92 % of the time
  instead of 11 %, the walk costs three times the energy, and it is 34 % off the speed asked instead of 14 %.
- **Rewards and commands** make the robot steerable. Without them it hardly turns when asked (3 %) and loses its
  heading (by 14&deg;, 43&deg; and 138&deg; over the three seeds). The rewards also keep the motors off their limit.
- **Turn commands and heading** alone account for the turning. Without them the robot ignores a turn command and
  drifts by 15&deg; in 20 s, while it tracks forward speed slightly better.
- **Randomisation** makes the walk robust. Without it 13 % of the robots fall, almost all under the strongest
  pushes, although tracking on a clean floor is a little better: that is the price of robustness.

### Sim-to-sim transfer: the same policies in MuJoCo

A policy that is trained and tested in one simulator may have learned that simulator instead of walking. So the 15
policies of the table take the same tests in [MuJoCo](https://mujoco.org), without any new training. The commands,
the pushes, the motor law and the metrics are the same code; only the physics behind them is exchanged
([`mujoco_robot.py`](src/ainexgym/mujoco_robot.py)).

<p align="center"><img src="docs/assets/engines.png" width="100%" alt="Results of 15 policies in Genesis against MuJoCo, close to the diagonal"></p>

<sub>One dot per trained policy: its result in Genesis (across) and in MuJoCo (up). On the dashed line, the engine
makes no difference.</sub>

- **The policy walks as well as at home.** No falls in the same 1200 walks, 2.4 &plusmn; 1.8&deg; off its heading,
  13.4 &plusmn; 0.7 % off the speed asked, 76 &plusmn; 5 % of the turn rate asked.
- **Each design choice keeps its worth.** Of the 44 comparisons in which all seeds of one variant beat all seeds of
  another in Genesis, 38 come out the same way in MuJoCo and none the other way round.
- **One number was luck.** Without the robot and motor model, the robot is 1.6&deg; off its heading in Genesis but
  10.6 &plusmn; 9.2&deg; in MuJoCo, and 7.2 &plusmn; 2.1&deg; when the Genesis test itself is repeated on a CPU.

Genesis follows MuJoCo's law of contact, so this rules out quirks of one implementation; it does not replace a test on
the real robot. Changing the physics itself gives the same picture. With half the time step, another friction cone or
softer contacts, the policy never falls, and with sensor readings that arrive one physics step (5 ms) earlier, it falls
in 1 of 1200 walks. The policies trained without randomisation fall in 11 to 14 % of the walks, and in 36 % once the
readings arrive earlier: they have learned the timing of their simulator, too.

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
# watch the robot walk at 0.15 m/s (interactive viewer)
python scripts/play.py --vel 0.15

# drive it from the keyboard: W / S faster / slower, A / D turn, space stop
python scripts/teleop.py

# headless: record a video (PYOPENGL_PLATFORM=egl on machines without a display)
PYOPENGL_PLATFORM=egl python scripts/play.py --vel 0.15 --record walk.mp4 --seconds 8

# train from scratch on one GPU (about 4 h on an A100), or without one group of design choices
python scripts/train.py --variant v2 --seed 1
python scripts/train.py --variant v2-physics --seed 1
```

<details>
<summary><b>Reproduce the tests and the figures</b></summary>

```bash
export PYOPENGL_PLATFORM=egl
python scripts/compare.py --device cuda:0 --policy v1=v1:checkpoints/ainex_walk/model_1900.pt \
    --policy v2/s1=v2:logs/v2_s1/model_3000.pt --out docs/data/compare.json    # add every seed and ablation
python scripts/compare_mujoco.py --jobs 8            # the 15 policies in MuJoCo, on the CPU, about 10 min
python scripts/compare_tables.py docs/data/compare.json --mujoco docs/data/compare_mujoco.json    # the tables above
python scripts/plot_compare.py docs/data/compare.json --mujoco docs/data/compare_mujoco.json      # and the figures
python scripts/render_demos.py --variant v2 --checkpoint checkpoints/ainex_walk_v2/model.pt \
    --v1-checkpoint checkpoints/ainex_walk/model_1900.pt --out docs/demo/clips
python scripts/render_hero.py --variant v2 --out docs/assets/hero.gif
python scripts/export_web_demo.py --check            # the interactive page: robot, network, recordings
python scripts/render_trailer.py --device cuda:0 --out docs/assets/trailer     # GPU: shadows
```

Every figure is a PDF (vector) plus a PNG, typeset in Computer Modern for LaTeX papers. In the code the policy is
called `v2`; `v1` is an earlier version that serves as a baseline in the [design notes](docs/design-notes.md).
</details>

## How it works

The policy learns with PPO as an asymmetric actor-critic under domain randomisation, and a PD controller turns its
target angles into torques. The [demo page](https://jerryplain.github.io/AiNexGym/#how) explains each part with
pictures and formulas.

| | |
|---|---|
| **Action** | 12 leg-joint position offsets (scale 0.25 rad, clipped at 4) around a bent default stance; explicit PD in torque mode, k<sub>p</sub> 30, k<sub>d</sub> 1, &plusmn;4 N&middot;m, physics at 200 Hz, control at 100 Hz; arms and head hold a fixed pose |
| **Observation** | per frame (61): gait clock, command, torso angular velocity, projected gravity, joint positions and velocities, joint error to the gait reference, stance mask, last action; 5 frames stacked |
| **Critic** | the same frames plus the torso linear velocity, the randomised parameters, foot contacts and heights and the last push (76 per frame), available only in simulation |
| **Commands** | forward speed in [-0.1, 0.25] m/s, sideways in [-0.05, 0.05] m/s, yaw rate in [-0.5, 0.5] rad/s; half the robots hold a heading instead, 10 % stand |
| **Randomisation** | ground friction 0.3-1.2, torso mass -0.2 to +0.3 kg, PD gains &plusmn;20 %, motor strength &plusmn;15 %, a one-step latency for half the robots, a 0.3 m/s push every 4 s, sensor noise |
| **Episode** | 10 s; ends early when the torso tips over or drops too low |
| **Policy** | ELU MLP 512-256-128 for actor and critic, PPO (rsl-rl 1.0.2), 4096 robots, 3000 iterations |

## Project layout

```
AiNexGym/
├── src/ainexgym/
│   ├── env.py              # AinexEnv: scene, observations, randomisation
│   ├── rewards.py          # reward terms
│   ├── config.py           # task variants, PPO settings
│   ├── policy.py           # load a checkpoint as an inference policy
│   ├── render.py           # headless cameras
│   ├── mujoco_robot.py     # the same robot in MuJoCo, behind the calls of a Genesis scene
│   ├── viz.py              # figure style
│   └── assets/             # the AiNex model and its meshes
├── scripts/                # train, play, teleop, evaluate, compare, figures, demos
├── checkpoints/            # ainex_walk_v2 (the policy) and ainex_walk (v1, the baseline)
├── docs/                   # figures, test data, design notes and the interactive page
└── tests/
```

## Citation

If you use AiNexGym or build on its ideas, please cite it:

```bibtex
@software{zhou2025ainexgym,
  author = {Zhou, Shijie},
  title = {{AiNexGym}: Reinforcement Learning for Robust and Steerable Humanoid Walking},
  url = {https://github.com/JerryPlain/AiNexGym},
  year = {2025},
}
```

If you cite it, a ⭐ on this repository would be much appreciated. GitHub's **Cite this repository** button
(from [`CITATION.cff`](CITATION.cff)) gives the same reference in other formats.

## License

Apache 2.0, see [LICENSE](LICENSE). The AiNex robot description comes from
[Hiwonder/ainex](https://github.com/Hiwonder/ainex) (BSD) and the reward terms are adapted from
[Humanoid-Gym](https://github.com/roboterax/humanoid-gym) (BSD 3-Clause); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
