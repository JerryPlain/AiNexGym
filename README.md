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

<sub>100 simulated robots are controlled by the same trained network. The camera then moves down to one of them, which
walks, turns, is pushed sideways (2&times; slow motion) and stops. <a href="docs/assets/trailer.mp4">Full-resolution
video</a> &middot; rendered by <code>scripts/render_trailer.py</code>.</sub>

**[Interactive demo](https://jerryplain.github.io/AiNexGym/)** &nbsp;·&nbsp; **[Explained video](https://jerryplain.github.io/AiNexGym/#video)** &nbsp;·&nbsp; [Motivation](#motivation) &nbsp;·&nbsp; [Method](#method) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Ablation study](#ablation-study) &nbsp;·&nbsp; [Sim-to-sim transfer](#sim-to-sim-transfer-to-mujoco) &nbsp;·&nbsp; [Limitations](#limitations) &nbsp;·&nbsp; [Getting started](#getting-started)

</div>

---

AiNexGym teaches a small humanoid robot to walk in simulation. The robot is the
[Hiwonder AiNex](https://www.hiwonder.com/collections/all/products/ainex), which is about 40 cm tall. A neural network
controls its legs. It is trained with reinforcement learning, which means that the robot tries out movements, receives a
reward for good walking, and repeats more often what was rewarded.

- After the training, the robot walks at a given speed, turns and stands still on command. It did not fall once in 1,200
  test walks with pushes, on floors between slippery and grippy.
- The same policy passes the same tests in [MuJoCo](https://mujoco.org), a second simulator in which it was never trained.
- We also trained four variants in which one part of the design is missing. They show what each part is for. Without
  random changes in the simulation, for example, 13 % of the robots fall, and without turn commands the robot never
  learns to turn.

All results come from simulation, and a test on the real robot is still missing.

<table>
<tr>
<td align="center" width="33%"><img src="docs/demo/clips/walk.gif" width="100%" alt="The robot walks straight ahead"><br><sub>walking straight ahead</sub></td>
<td align="center" width="33%"><img src="docs/demo/clips/turn_left.gif" width="100%" alt="The robot turns left"><br><sub>turning left, commanded: 0.4 rad/s</sub></td>
<td align="center" width="33%"><img src="docs/demo/clips/turn_right.gif" width="100%" alt="The robot turns right"><br><sub>turning right, commanded: 0.4 rad/s</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/demo/clips/push.gif" width="100%" alt="The robot is pushed twice and keeps walking"><br><sub>pushed sideways after 2 s and 4 s</sub></td>
<td align="center"><img src="docs/demo/clips/stand.gif" width="100%" alt="The robot stands still"><br><sub>standing still on command</sub></td>
<td align="center"><a href="https://jerryplain.github.io/AiNexGym/"><b>Interactive demo &rarr;</b></a><br><sub>the trained network runs in the browser,<br>where the robot can be steered and pushed</sub></td>
</tr>
</table>

## Motivation

A robot of this size tips over easily. It stands on one foot most of the time while it walks, the floor is not the same
everywhere, its motors are not exact, and sometimes somebody bumps into it. Writing down a rule for every such situation
would be hard. In simulation, thousands of robots can practise at the same time, and a fall costs nothing.

However, the robot only learns what the simulation contains. If it is never told to turn, it cannot find out what this
command means, and if it is never pushed, it does not learn to catch itself. The result therefore depends on many design
choices, from the model of the motors to the reward. This project measures what they contribute.

## Method

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="Pipeline in five parts. a: the policy reads five observations with 61 values each and chooses 12 target angles, and a PD controller turns them into torques. b: 4,096 robots train at once, each with its own floor, mass and motors. c: the reward of one second of walking, made of gait, command, posture and smooth motion. d: PPO compares the outcome of a try with the expectation of the critic. e: four variants in which one part of the design is replaced."></p>

<sub>The trained policy controls the legs (a). It learns this with 4,096 simulated robots (b), a reward for good walking (c) and the algorithm PPO (d). The variants (e) show what each part of the design is for.</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** The policy π<sub>θ</sub> reads the last five observations. The cells show one recorded reading, with negative values in violet, positive values in green, and stronger colours for values that are large within their row. Among them are a gait clock, the command *v*\* and the difference between the joint angles and a reference gait. The action *a<sub>t</sub>* moves the target angles *q*\* of the 12 leg joints away from a bent stance *q*<sub>0</sub>, and a PD controller turns the targets into motor torques *τ*. The curves show the right knee during one second.
- **(b)** In training, the same policy walks 4,096 robots in Genesis. Each of them has its own floor, mass and motors (the dots are eight recorded robots), half of them act 10 ms late, and every 4 s a robot gets a push of up to 0.3 m/s.
- **(c)** The reward of one recorded second is 7.87. Most of it is paid for the gait, which means that hips, knees and ankles follow the reference and that the feet touch the floor at the right time (black: contact, grey: gait clock), and for following the command. The green dots are measured values.
- **(d)** PPO compares what happened with what the critic *V<sub>φ</sub>* had expected. In the 36 tries, the robot starts in the same state and gets the same push of 0.42 m/s, and only the random part of its actions differs. Each curve adds the reward earned so far to what the critic still expects. Nine robots fell. Actions with an advantage *A<sub>t</sub>* > 0 become more likely, where *ρ<sub>t</sub>* is the probability of an action under the new policy divided by the one under the old policy. The critic is only needed in training, so it may also read values that the robot cannot measure.
- **(e)** In each variant, one part of the design is replaced by a simpler setting, and everything else stays the same. Robot and motors: stiff position control, whose motors reach their limit at an error of 1.1°, and the original collision shapes and joint limits. Reward and commands: a much narrower reward for the speed, straight knees as the basic stance, and no turn commands. Turn commands: the robot is only told to walk straight ahead or sideways. Randomisation: all robots live in the same world (red marks).

</details>

### (a) Policy and motors

The *policy* is the neural network that controls the robot. A hundred times per second, it reads the command, the tilt and
rotation of the torso, the angles and speeds of the leg joints, and a clock that says which foot should be on the floor. It
answers with a target angle $`q^*`$ for each of the 12 leg joints. The arms and the head are held still.

A *PD controller* turns each target angle into a motor torque. It pulls the joint towards the target like a spring and
slows it down like a damper:

```math
\tau = k_p\,(q^* - q) - k_d\,\dot q, \qquad |\tau| \le 4\ \text{N m}
```

With our gain $`k_p = 30`$ N&middot;m/rad, a knee that is 5&deg; away from its target is pulled with 2.6 N&middot;m, and the
motor reaches its limit only at an error of 7.6&deg;. A much stiffer controller would reach the limit at about 1&deg;, and
the motors would then jump between full torque in one direction and full torque in the other.

### (b) 4,096 different robots

The policy is trained in [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) on 4,096 robots at the same time. No
simulation is exact, so every robot gets a slightly different one. Some walk on a slippery floor with weak motors, others
are heavier or react 10 ms late, and every four seconds each robot is pushed. This is called *domain randomisation*. The
policy is not told these values and has to find a way of walking that works for all of them.

Every three seconds, each robot receives a new command. Half of the robots are told to hold a direction, and a simple
controller computes the turn rate for them. One robot in ten is told to stand still.

### (c) Reward

The reward is a number that says how good the last moment was. Most of it is paid for a regular gait, in which the joints
follow a simple reference step and the feet touch the floor when the clock says so, and for following the command. Smaller
parts are paid for an upright posture and for smooth movements. The terms are adapted from
[Humanoid-Gym](https://github.com/roboterax/humanoid-gym).

A term only helps if a small improvement already earns more. The term for the speed is therefore a wide Gaussian curve
around the commanded velocity $`v^*`$:

```math
r = \exp\left(-\frac{\lVert v^* - v \rVert^2}{\sigma^2}\right), \qquad \sigma = 0.1\ \text{m/s}
```

A robot that should walk at 0.15 m/s but stands still gets 0.11 from this term, and at 0.10 m/s it already gets 0.78. With
a much narrower curve, both values would be close to zero, and there would be nothing to learn from the difference.

### (d) Training with PPO

A good movement often pays off only later, for example because the robot does not fall a second afterwards. A second
network, the *critic*, therefore predicts how much reward is still to come. During the training, the robots change their
actions a little at random. If the outcome is better than the critic predicted, these actions become more likely, and
otherwise less likely.

The algorithm is *proximal policy optimization* (PPO). It keeps every update small, so that the policy does not lose what
it has already learned:

```math
\max\ \mathbb E\Big[\min\big(\rho A,\ \mathrm{clip}(\rho,\ 0.8,\ 1.2)\,A\big)\Big]
```

Here $`A`$ is how much better an action turned out than predicted, and $`\rho`$ is how much more likely it is with the new
policy than with the old one. Because $`\rho`$ is clipped, a change of more than 20 % brings no further gain. The critic is
needed only in training, so it may also read values that a real robot cannot measure, such as the friction of the floor.
One training takes about four hours on one GPU.

### (e) Variants

To find out what the parts of the design contribute, we replaced one part at a time by a simpler setting and trained the
robot again. This is called an *ablation study*, and its results are [below](#ablation-study). The table lists the design
choices, and the [design notes](docs/design-notes.md) explain each of them with formulas and measurements.

| | design choice | purpose |
|---|---|---|
| [robot model](docs/design-notes.md#a-robot-model-simulate-the-robot-that-exists) | no contact between parts hidden inside the hip; joint limits like a human leg | at rest only the feet touch anything, and the knees bend forwards |
| [motors](docs/design-notes.md#b-actuator-a-joint-is-a-spring-not-a-switch) | a soft PD controller, linear up to an error of 7.6&deg; | a joint behaves like a spring and not like an on-off switch |
| [reward](docs/design-notes.md#c-reward-every-term-must-have-a-slope) | tracking rewards as wide as the range of the commands, a bent default stance, higher weights for the gait terms | every term shows the direction in which the policy can improve |
| [commands](docs/design-notes.md#d-commands-the-policy-only-learns-inputs-that-vary) | random turn rates; half of the robots hold a heading | the policy learns what a turn command means |
| [randomisation](docs/design-notes.md#e-robustness-train-on-every-robot-and-floor-it-may-meet) | random friction, mass, motors, delay, sensor noise and pushes | the robot stays on its feet after a push and on a slippery floor |
| [training data](docs/design-notes.md#f-training-pipeline-the-learner-must-see-correct-data) | when one robot starts again, only its own stored measurements are cleared; the outputs of the policy are kept inside their range | the policy learns from correct data, and every output has an effect |

### Inputs, reward terms and settings

<details>
<summary><b>Inputs of the policy and their purpose</b></summary>
<br>

One reading has 61 values. The policy receives the last five readings at once, which are 305 values.

| input | values | what it tells the policy |
|---|:---:|---|
| gait clock, as sine and cosine | 2 | the current moment of the step cycle, which takes one second |
| stance mask | 2 | which foot should be on the ground at this moment |
| command: forward speed, sideways speed and turn rate | 3 | what the robot should do |
| angular velocity of the torso | 3 | how fast the body turns or tips over |
| direction of gravity, seen from the torso | 3 | how far the body leans |
| joint angles and joint velocities | 24 | where the legs are and how they move |
| difference between the joint angles and the reference step | 12 | how far the legs are from the gait that is rewarded |
| last action | 12 | its previous output, because jumps from one output to the next are penalised |

The critic reads the same values without the sensor noise. It also reads 15 values that are available only in
simulation, namely the true velocity of the torso, the randomised parameters, the contacts and heights of the feet, and
the last push. One of its readings therefore has 76 values.

</details>

<details>
<summary><b>Reward terms and their purpose</b></summary>
<br>

The share says how much of the total reward of the trained policy, counted without signs, comes from each group. The
weights are in [`config.py`](src/ainexgym/config.py) and the formulas in [`rewards.py`](src/ainexgym/rewards.py).

| group | share | what is rewarded | purpose |
|---|:---:|---|---|
| gait | 45.9&nbsp;% | hip, knee and ankle follow a reference step | shows the robot what a step looks like |
| | | each foot is on the ground or in the air as the gait clock says | a regular rhythm |
| | | a foot stays in the air for up to 0.5 s | longer steps |
| | | the swinging foot is 3 cm above the ground | the foot does not drag over the floor |
| | | feet on the ground do not slide, and feet and knees keep a distance of 6 to 16 cm | firm steps in which the legs do not touch |
| command | 31.7&nbsp;% | speed and turn rate are close to the command | the robot goes where it is told |
| | | the forward speed is between 50 and 120 % of the commanded one | standing still does not pay off |
| | | the torso does not bounce or rock | a steady walk |
| posture | 19.6&nbsp;% | the torso is level and 22 cm above the ground, and the legs stay near the default stance | an upright walk |
| regularisation | 2.8&nbsp;% | the speed of the torso does not change suddenly | a steady walk |
| | | penalties for jumps between actions, high torques, and fast or jerky joint movements | smooth movements with little effort |
| | | penalties for joint angles near their limits and for outputs beyond the allowed range | the joints stay away from their hard stops, and every output has an effect |
| | | a penalty when the torso touches anything | the robot stands on its feet only |

</details>

<details>
<summary><b>Settings of the training</b></summary>
<br>

| | |
|---|---|
| **Action** | target angles of the 12 leg joints as offsets from a bent default stance (scale 0.25 rad, clipped at 4); arms and head hold a fixed pose |
| **PD controller** | explicit, in torque mode, k<sub>p</sub> 30, k<sub>d</sub> 1, &plusmn;4 N&middot;m; physics at 200 Hz, control at 100 Hz |
| **Commands** | forward speed in [-0.1, 0.25] m/s, sideways speed in [-0.05, 0.05] m/s, turn rate in [-0.5, 0.5] rad/s; half of the robots hold a heading instead, 10 % stand |
| **Randomisation** | ground friction 0.3-1.2, torso mass -0.2 to +0.3 kg, PD gains &plusmn;20 %, motor strength &plusmn;15 %, a delay of one step (10 ms) for half of the robots, a push of up to 0.3 m/s along each axis every 4 s, sensor noise |
| **Episode** | 10 s; ends early when the torso tips over or drops too low |
| **Networks** | ELU MLP 512-256-128 for policy and critic |
| **Training** | PPO (rsl-rl 1.0.2), 4096 robots, 3000 iterations |

</details>

## Results

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Results in seven parts. a: one robot after 0, 100, 400 and 3,000 iterations of training. b: reward and time until a fall over the training. c: six measurements for five designs. d: robots that fell after a push, none with the full design and 101 of 240 without randomisation. e, f: paths when walking straight and when turning. g: speeds and turn rates in Genesis and MuJoCo."></p>

<sub>The robot during the training (a, b), the full design compared with the four variants (c to f), and the full design in two simulators (g).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** The same robot is told to walk at 0.15 m/s and gets the same push at four stages of one training.
- **(b)** Mean reward per episode and mean time until the robot falls, with new commands, pushes and worlds in every episode. An episode lasts at most 10 s. The dashed lines mark the stages in (a).
- **(c)** Five designs in the same tests, with bars and numbers for the mean and a dot for each of the three trainings. In the variants, one part of the full design is replaced by a simpler setting. The heading is measured after 20 s of walking straight ahead, the turn rate is the share of the commanded rate that was reached, and the falls are counted over 1,200 walks with pushes of up to 0.4 m/s on five floors. Without the motor model, the motors are at their torque limit 92 % of the time. Its small heading error is chance, because it is 7° when the test is repeated on a CPU and 11° in MuJoCo. Without the reward design, one of the three policies fell in the speed test and is left out of that mean.
- **(d)** Each dot is one robot after the strongest push, and red robots fell. The three blocks are the three trainings, and the five columns of a block are five floors from slippery to rough.
- **(e)** Paths of all trainings in 20 s, seen from above.
- **(f)** Paths during 8 s at 0.1 m/s. A policy that was trained without turn commands walks almost straight ahead whatever it is told.
- **(g)** The three policies of the full design were trained in Genesis and took the same tests in MuJoCo. Commanded speeds and turn rates are on the horizontal axes, measured ones on the vertical axes, and a perfect robot would lie on the grey line. None of the robots fell in 1,200 walks in either simulator.

</details>

The policy was trained three times with different random seeds. In the tables, every number is the mean of the three
trainings, followed by the standard deviation. The tests run without randomisation, so the only disturbances are the ones
that the tables name.

### Tests of the full design

| | test | result |
|---|---|:---:|
| **Steering** | heading error after 20 s of walking straight ahead | 2.1 &plusmn; 1.4&deg; |
| | sideways drift after 20 s | 0.17 &plusmn; 0.09 m |
| | distance walked in 20 s, commanded: 3 m | 2.68 &plusmn; 0.02 m |
| | error of the forward speed, commanded: 0.05-0.25 m/s | 13.5 &plusmn; 0.8 % |
| | share of the commanded turn rate that is reached, commanded: &plusmn;0.4 rad/s | 76 &plusmn; 3 % |
| **Robustness** | falls with pushes of 0-0.4 m/s and ground friction of 0.3-1.2 | 0 % |
| **Gait** | foot contacts that match the gait clock | 93 % |
| | knee in front of the line from hip to ankle (positive: it bends forwards) | +41 mm |
| | peak force on a foot | 4.6 &plusmn; 2.0 body weights |
| **Effort** | time that a leg motor spends at its torque limit | 11 &plusmn; 1 % |
| | cost of transport (energy per metre, divided by the weight) | 5.7 &plusmn; 0.3 |

The robot keeps its direction but walks a little too slowly, so it covers 2.68 m in 20 seconds instead of 3 m.

In the test with pushes, 400 robots per training walk for 10 seconds and are pushed twice in random directions. A push
changes the velocity of the robot at once by up to 0.4 m/s, and the friction of the floor ranges from 0.3 (slippery) to 1.2
(grippy). None of the 1,200 robots fell.

### Ablation study

Each variant was trained three times and took the same tests as the full design.

| variant | heading error<br>(deg) &darr; | speed error<br>(%) &darr; | turn rate<br>reached (%) &uarr; | falls<br>(%) &darr; | torque at<br>limit (%) &darr; | cost of<br>transport &darr; |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **full design** | 2.1&nbsp;&plusmn;&nbsp;1.4 | 13.5&nbsp;&plusmn;&nbsp;0.8 | 76&nbsp;&plusmn;&nbsp;3 | 0 | 11&nbsp;&plusmn;&nbsp;1 | 5.7&nbsp;&plusmn;&nbsp;0.3 |
| without robot and motor model | 1.6&nbsp;&plusmn;&nbsp;0.3<sup>1</sup> | 33.8&nbsp;&plusmn;&nbsp;6.8 | 40&nbsp;&plusmn;&nbsp;3 | 0.2&nbsp;&plusmn;&nbsp;0.2 | 92 | 17.4&nbsp;&plusmn;&nbsp;0.8 |
| without reward and command design | 65.2&nbsp;&plusmn;&nbsp;53.1<sup>2</sup> | 37.2&nbsp;&plusmn;&nbsp;4.9<sup>3</sup> | 3&nbsp;&plusmn;&nbsp;9 | 4.5&nbsp;&plusmn;&nbsp;1.3 | 92&nbsp;&plusmn;&nbsp;1 | 9.5&nbsp;&plusmn;&nbsp;0.4 |
| without turn commands and heading | 14.6&nbsp;&plusmn;&nbsp;6.3 | 9.1&nbsp;&plusmn;&nbsp;0.7 | 0 | 0.5&nbsp;&plusmn;&nbsp;0.7 | 12&nbsp;&plusmn;&nbsp;2 | 5.5&nbsp;&plusmn;&nbsp;0.2 |
| without randomisation | 1.6&nbsp;&plusmn;&nbsp;0.8 | 10.7&nbsp;&plusmn;&nbsp;1.5 | 85&nbsp;&plusmn;&nbsp;5 | 12.8&nbsp;&plusmn;&nbsp;4.9 | 14&nbsp;&plusmn;&nbsp;1 | 6.1&nbsp;&plusmn;&nbsp;0.1 |

<sub>The separate resets and the limited outputs are part of every variant. <sup>1</sup> This value is low by chance. It
is 7.2 &plusmn; 2.1&deg; when the test is repeated on a CPU, and 10.6 &plusmn; 9.2&deg; in MuJoCo. <sup>2</sup> 14&deg;,
43&deg; and 138&deg; in the three trainings. <sup>3</sup> One of the three policies fell during the speed test and is left
out of this mean.</sub>

- **Robot and motor model.** Without it, the motors are at their limit almost all the time, the robot needs three times the
  energy, and it misses the commanded speed by 34 % instead of 14 %.
- **Reward and command design.** Without it, the robot can hardly be steered, and its motors are at their limit as well.
- **Turn commands.** Without them, the robot does not turn when it is told to. It follows the forward speed slightly better
  than the full design.
- **Randomisation.** Without it, many robots fall after the strongest pushes. When nothing disturbs the robot, this variant
  follows the commands a little more closely, so the robustness costs some precision.

### Sim-to-sim transfer to MuJoCo

A policy that is trained and tested in the same simulator may depend on peculiarities of this simulator. We therefore
repeated the tests in [MuJoCo](https://mujoco.org) without training again. The commands, the pushes, the motor model and
the measurements use the same code in both cases, and only the physics is exchanged
([`mujoco_robot.py`](src/ainexgym/mujoco_robot.py)).

| full design | Genesis | MuJoCo |
|---|:---:|:---:|
| falls in 1200 walks | 0 | 0 |
| heading error after 20 s | 2.1 &plusmn; 1.4&deg; | 2.4 &plusmn; 1.8&deg; |
| error of the forward speed | 13.5 &plusmn; 0.8 % | 13.4 &plusmn; 0.7 % |
| turn rate reached | 76 &plusmn; 3 % | 76 &plusmn; 5 % |

The full design walks equally well in both simulators, and the differences between the variants remain. In Genesis there
are 44 comparisons in which all three trainings of one variant are better than all three trainings of another. In MuJoCo,
38 of them have the same outcome, and none has the opposite one.

<details>
<summary>All 15 policies in both simulators, and tests with changed physics</summary>
<br>

<p align="center"><img src="docs/assets/engines.png" width="100%" alt="Five diagrams with the results of 15 policies in Genesis against their results in MuJoCo; most dots lie close to the diagonal"></p>

<sub>Each dot is one trained policy, with its result in Genesis on the horizontal axis and its result in MuJoCo on the
vertical axis. On the dashed line, both simulators give the same result.</sub>

We also changed the physics in MuJoCo. With half the time step, another friction cone or softer contacts, the full design
still never falls. If the sensor readings arrive one physics step (5 ms) earlier, it falls in 1 of 1,200 walks. The
policies that were trained without randomisation fall in 11 to 14 % of the walks, and in 36 % if the readings arrive
earlier, so they have also adapted to the timing of the simulator in which they were trained.

</details>

## Limitations

- The robot walks more slowly than commanded at every speed, and it reaches only about three quarters of the commanded
  turn rate. A higher-level controller has to correct the rest, as the heading controller does in the straight walk.
- The robot sets its feet down hard. The peak force is 4.6 times the body weight on average, and it differs a lot between
  the three trainings.
- All tests run in simulation. Genesis uses the same contact law as MuJoCo, so the transfer rules out errors that belong
  to one implementation, but it does not replace a test on the real robot.

## Getting started

### Installation

```bash
git clone https://github.com/JerryPlain/AiNexGym.git && cd AiNexGym
conda create -n ainexgym python=3.10 -y          # or any Python 3.10 - 3.12 venv
conda activate ainexgym
pip install torch                                 # CUDA build to train, CPU is enough to play
pip install -e ".[viz,dev]"
pytest                                            # about a minute
```

`pip` installs rsl-rl 1.0.2 and the exact commit of Genesis with which the policies were trained.

### Quick start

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
python scripts/paper_figures/draw.py                 # the two large figures above, needs lualatex
python scripts/render_demos.py --variant v2 --checkpoint checkpoints/ainex_walk_v2/model.pt \
    --v1-checkpoint checkpoints/ainex_walk/model_1900.pt --out docs/demo/clips
python scripts/render_hero.py --variant v2 --out docs/assets/hero.gif
python scripts/export_web_demo.py --check            # the interactive page: robot, network, recordings
python scripts/render_trailer.py --device cuda:0 --out docs/assets/trailer     # GPU: shadows
```

Every figure is available as PDF (vector) and PNG for LaTeX papers. In the code the policy is
called `v2`, and `v1` is an earlier version that serves as a baseline in the [design notes](docs/design-notes.md).
</details>

## Project layout

```
AiNexGym/
├── src/ainexgym/
│   ├── env.py              # AinexEnv: scene, observations, randomisation
│   ├── rewards.py          # reward terms
│   ├── config.py           # task variants, PPO settings
│   ├── policy.py           # load a checkpoint as an inference policy
│   ├── render.py           # headless cameras
│   ├── mujoco_robot.py     # the same robot in MuJoCo, with the interface of a Genesis scene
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
