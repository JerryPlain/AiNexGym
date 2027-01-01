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

In this project, a small humanoid robot learns to walk in simulation. The robot is the
[Hiwonder AiNex](https://www.hiwonder.com/collections/all/products/ainex), which is about 40 cm tall. A neural network
controls its legs and is trained with reinforcement learning, which means that the robot tries out movements, receives a
reward for good walking, and repeats more often what was rewarded. After the training it walks at a given speed, turns
and stands still on command, and stays on its feet when it is pushed or when the floor is slippery.

How well this works depends on how the training is set up. If a part of the setup is left out, the robot still walks, but
depending on the part it ignores the command to turn, runs its motors at their limit almost all the time, or falls when
it is pushed. We therefore measured which design choice prevents which of these faults.

In 1200 test walks with pushes, on floors between slippery and grippy, the robot did not fall once. After 20 seconds of
walking straight ahead, it is about 2&deg; off the direction that it was given. We repeated the tests in
[MuJoCo](https://mujoco.org), a second simulator in which it was never trained, and it did not fall there either. All
results come from simulation, so they do not replace a test on the real robot.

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

A humanoid robot of this size tips over easily. While it walks, it stands on one foot most of the time, the floor is not
the same everywhere, its motors are not exact, and sometimes somebody bumps into it. It would be hard to write down a
rule for every such situation. We therefore let the robot learn to walk in simulation, where thousands of robots can
practise at the same time and a fall costs nothing.

However, the robot only learns what the simulation contains. If it never receives a command to turn there, it cannot
find out what such a command means, and if it is never pushed, it does not learn to catch itself. This is why the result
depends on many design choices, from the model of the motors to the reward. To measure what they contribute, we also
trained the robot without one group of these choices at a time and compared the results. This is called an *ablation
study*.

## Method

The figure shows how the policy controls the robot and how it is trained. Below are one robot at four stages of its
training, two of the design choices, and the results in a second simulator.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="a: the control loop. The policy reads five observations with 61 values each and chooses 12 target angles, and a PD controller turns them into torques. b: the training with 4096 different robots, the parts of the reward, and PPO with a critic. c: the same robot after 0, 100, 400 and 3000 iterations. It falls with the untrained network and later walks 0.27, 0.42 and 0.50 m in 4 seconds. d: of 240 pushed robots, none falls with the full design and 101 fall without randomisation. e: paths of robots that are told to turn left, go ahead and turn right. f: results in Genesis and in MuJoCo."></p>

<sub>(a) A hundred times per second, the policy &pi;<sub>&theta;</sub> reads the last five observations. Each of them
has 61 values (blue is positive, orange is negative), among them how far the joints are from a reference gait and what
the policy chose last. It answers with a target angle <i>q</i><sup>*</sup> for each of the 12 leg joints, and a PD
controller turns the target angles into motor torques <i>&tau;</i>. The curves show the right knee during one second.
(b) For the training, 4,096 robots walk with the same policy in simulation. Each has its own floor, mass and motors (the
dots are eight of them), and from time to time a robot is pushed (red arrows). The reward <i>r<sub>t</sub></i> adds up
points for a regular gait, for following the command, and for an upright and smooth movement. The critic <i>V</i>
predicts how much reward is still to come. In the three tries, the robot starts in the same state and gets the same
push, but its actions are changed a little at random. <i>R</i> &minus; <i>V</i> says how much better or worse a try
turned out than predicted. PPO averages such differences over shorter and longer periods (<i>A<sub>t</sub></i>) and
changes the weights <i>&theta;</i> so that actions with <i>A<sub>t</sub></i> &gt; 0 become more likely. Here
<i>&rho;<sub>t</sub></i> is the probability of an action under the new policy, divided by the one under the old policy.
(c) The robot is told to walk at 0.15 m/s and receives the same push at every stage of one training. (d) Each robot is
pushed with 0.4 m/s. The three blocks are three trainings, and the five columns of a block are five floors, from
slippery to rough. The red robots fell. (e) Paths during 8 s at 0.1 m/s, seen from above. A policy that was trained
without turn commands walks almost straight ahead, whatever it is told. (f) Mean of three trainings. The walks are on
five different floors and with pushes of up to 0.4 m/s. MuJoCo was never used in the training.</sub>

The following sections explain the method with one example, a robot that is told to walk straight ahead at 0.15 m/s.

### Policy and PD controller

While it walks, the robot has to correct its balance all the time. A neural network, which is called the *policy*,
therefore decides a hundred times per second how the legs should move next. It reads the command, how the torso leans
and turns, the angles and velocities of the leg joints, and a gait clock, which says which foot should be on the ground.
Its output is a target angle for each of the 12 leg joints. The arms and the head are held still.

A target angle alone does not move a joint. A *PD controller* turns it into a motor torque, which pulls the joint
towards the target like a spring and slows it down like a damper:

```math
\tau = k_p\,(q^* - q) - k_d\,\dot q, \qquad |\tau| \le 4\ \text{N m}
```

Here $`q^*`$ is the target angle, $`q`$ the angle of the joint and $`\dot q`$ its velocity. The gains are
$`k_p = 30`$ N&middot;m/rad and $`k_d = 1`$ N&middot;m&middot;s/rad. A knee that is 5&deg; away from its target, for
example, is pulled towards it with 2.6 N&middot;m. The motor reaches its limit of 4 N&middot;m only when the error is
larger than 7.6&deg;.

### Robot and motor model

If the PD controller were much stiffer, an error of about 1&deg; would already lead to the full torque, and the motor
would work like a switch between full torque forwards and full torque backwards. The original model of the robot also
causes trouble, because the collision shapes of some parts inside the hip overlap. The simulator pushes these parts
apart all the time, with a force of about 210 times the weight of the robot.

We therefore use the soft controller described above, remove the contacts between the hidden parts, and limit the joints
to the range of a human leg, so that the knees cannot bend backwards. Without these changes, the motors are at their
torque limit 92 % of the time instead of 11 %, and the robot needs three times the energy for the same distance.

### Reward

It would be hard to prescribe how every joint has to move at every moment, but it is possible to describe good walking.
In reinforcement learning, this description is the *reward*, a number that the robot receives at every time step. Our
reward is high when the legs follow the gait clock and a simple reference step, when the robot moves as commanded, and
when its body stays upright. Jerky movements and high torques are penalised. The reward is the sum of several such terms,
which are adapted from [Humanoid-Gym](https://github.com/roboterax/humanoid-gym).

A term only helps the training if a small improvement already increases the reward. The term for the right speed is
therefore a wide Gaussian curve around the commanded velocity $`v^*`$:

```math
r = \exp\left(-\frac{\lVert v^* - v \rVert^2}{\sigma^2}\right), \qquad \sigma = 0.1\ \text{m/s}
```

If the robot is told to walk at 0.15 m/s but stands still, this term gives 0.11. At 0.10 m/s it already gives 0.78, so
walking a little faster pays off. With a much narrower curve, the reward would be close to zero in both cases, and there
would be nothing to learn from the difference.

### Commands

A network learns the meaning of an input only if this input changes during the training. If the commanded turn rate is
always zero, the policy later ignores it. Every robot therefore receives a new random speed and turn rate every three
seconds, and one robot in ten is told to stand still. Half of the robots receive a *heading*, that is a direction to walk
in, instead of a turn rate. A simple controller then computes the turn rate that keeps them in this direction. If a robot
has turned 10&deg; to the left, for example, it is told to turn right at 5&deg; per second. The same controller is used
in the test of the straight walk.

Without turn commands and headings in the training, the robot does not turn at all when it is told to, and after 20
seconds of walking straight ahead it is 15&deg; off its heading. If the reward is simplified as well, it is 65&deg; off
on average, and its motors are at their torque limit 92 % of the time.

### Training with PPO

A good movement often pays off only later, for example because the robot does not fall a second afterwards. The policy is
therefore trained together with a second network, the *critic*, which predicts how much reward is still to come. The
robots change their actions a little at random. If the outcome is better than the critic predicted, the changed actions
become more likely, and otherwise less likely. The algorithm that we use for this is *proximal policy optimization*
(PPO). It keeps every update small, so that the policy does not lose what it has already learned:

```math
\max\ \mathbb E\Big[\min\big(\rho A,\ \mathrm{clip}(\rho,\ 0.8,\ 1.2)\,A\big)\Big]
```

Here $`A`$ is how much better an action turned out than predicted, and $`\rho`$ is how much more likely it is with the
new policy than with the old one. Because $`\rho`$ is clipped, a change of more than 20 % brings no further gain.

We simulate 4096 robots at the same time in [Genesis](https://github.com/Genesis-Embodied-AI/Genesis), and the training
takes about four hours on one GPU.

### Domain randomisation

No simulation is exact, and a policy that has practised with one robot on one floor can fail as soon as something is
different. With *domain randomisation*, every robot is simulated a little differently. One of them may walk on a slippery
floor with weak motors, while another one is heavier and its motors react late. The sensor readings are noisy, and every
four seconds each robot is pushed in a random direction.

The policy is not told these values and has to find a way of walking that works for all of them. The critic is told the
values, because it is needed only during the training and predicts better with them. This combination is called an
*asymmetric actor-critic*, where the actor is the policy. Without the randomisation, 13 % of the robots fall in the
tests with pushes, and with it none of them does.

### Overview of the design choices

The [design notes](docs/design-notes.md) explain every choice with its formulas and measurements, and the
[demo page](https://jerryplain.github.io/AiNexGym/#how) shows the main parts of the method in pictures.

| | design choice | purpose |
|---|---|---|
| [robot model](docs/design-notes.md#a-robot-model-simulate-the-robot-that-exists) | no contact between parts hidden inside the hip; joint limits like a human leg | at rest only the feet touch anything, and the knees bend forwards |
| [motors](docs/design-notes.md#b-actuator-a-joint-is-a-spring-not-a-switch) | a soft PD controller, linear up to an error of 7.6&deg; | a joint behaves like a spring and not like an on-off switch |
| [reward](docs/design-notes.md#c-reward-every-term-must-have-a-slope) | tracking rewards as wide as the range of the commands, a bent default stance, higher weights for the gait terms | every term shows the direction in which the policy can improve |
| [commands](docs/design-notes.md#d-commands-the-policy-only-learns-inputs-that-vary) | random turn rates; half of the robots hold a heading | the policy learns what a turn command means |
| [randomisation](docs/design-notes.md#e-robustness-train-on-every-robot-and-floor-it-may-meet) | random friction, mass, motors, delay, sensor noise and pushes | the robot stays on its feet after a push and on a slippery floor |
| [training data](docs/design-notes.md#f-training-pipeline-the-learner-must-see-correct-data) | when one robot starts again, only its own stored measurements are cleared; the outputs of the policy are kept inside their range | the policy learns from correct data, and every output has an effect |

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

The policy was trained three times with different random seeds. Every number is the mean of the three trainings, followed
by the standard deviation. The tests run in Genesis without randomisation, so the only disturbances are the ones that the
table names.

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Paths of the straight walk, commanded against measured speed, commanded against measured turn rate, and a table of falls that contains only zeros"></p>

<sub>(a) Top view of 20 s of walking at 0.15 m/s, with one line for each training. (b), (c) Commanded speed and turn rate
("asked") against the measured ones, with one dot for each training. (d) Percentage of robots that fall in 10 s of
walking when they are pushed after 3 s and 6 s, for every push speed and ground friction (16 robots per cell and
training).</sub>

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

The robot of the example keeps its direction but walks a little too slowly, so it covers 2.68 m in 20 seconds instead of
3 m.

In the robustness test, 400 robots per training walk for 10 seconds and are pushed twice in random directions. A push
changes the velocity of the robot at once, by up to 0.4 m/s, and the floors range from slippery (friction 0.3) to grippy
(1.2). None of the 1200 robots fell.

### Ablation study

For the ablation study, one group of design choices at a time was replaced by a simpler setting. Each variant was trained
three times and took the same tests as the full design.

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

<p align="center"><img src="docs/assets/compare_ablation.png" width="100%" alt="Heading error, speed error, falls and time at the torque limit of the five variants, their paths when they are told to walk straight ahead, and the fall rates of two variants"></p>

<sub>The minus sign in the labels means "without". (a)-(d) One bar for each variant and one dot for each training. A
robot that falls during a test counts as 100 % speed error. (e) Paths of all trainings when the robot is told to walk
straight ahead. (f), (g) Percentage of robots that fall, for the two variants that fall most often.</sub>

Without the robot and motor model, the motors are at their limit almost all the time, and the robot misses the commanded
speed by 34 % instead of 14 %. Without the reward and command design, it can hardly be steered, and the motors are at
their limit as well. If only the turn commands and headings are missing, the robot does not turn either, but it follows
the forward speed slightly better than the full design.

Without randomisation, the robot often falls after the strongest pushes. When nothing disturbs it, however, this variant
follows the commands a little more closely, so the robustness costs some precision.

### Sim-to-sim transfer to MuJoCo

A policy that is trained and tested in the same simulator may depend on peculiarities of this simulator. We therefore
repeated the tests in [MuJoCo](https://mujoco.org) with all 15 policies (five variants with three trainings each),
without training them again. This is called *sim-to-sim transfer*. The commands, the pushes, the motor model and the
measurements use the same code in both cases, and only the physics is exchanged
([`mujoco_robot.py`](src/ainexgym/mujoco_robot.py)).

<p align="center"><img src="docs/assets/engines.png" width="100%" alt="Five diagrams with the results of 15 policies in Genesis against their results in MuJoCo; most dots lie close to the diagonal"></p>

<sub>Each dot is one trained policy, with its result in Genesis on the horizontal axis and its result in MuJoCo on the
vertical axis. On the dashed line, both simulators give the same result.</sub>

| full design | Genesis | MuJoCo |
|---|:---:|:---:|
| falls in 1200 walks | 0 | 0 |
| heading error after 20 s | 2.1 &plusmn; 1.4&deg; | 2.4 &plusmn; 1.8&deg; |
| error of the forward speed | 13.5 &plusmn; 0.8 % | 13.4 &plusmn; 0.7 % |
| turn rate reached | 76 &plusmn; 3 % | 76 &plusmn; 5 % |

The policy with the full design walks equally well in both simulators, and the differences between the variants remain. In
Genesis there are 44 comparisons in which all three trainings of one variant are better than all three trainings of
another. In MuJoCo, 38 of them have the same outcome and none has the opposite one.

We also changed the physics in MuJoCo. With half the time step, another friction cone or softer contacts, the policy still
never falls. If the sensor readings arrive one physics step (5 ms) earlier, it falls in 1 of 1200 walks. The policies that
were trained without randomisation fall in 11 to 14 % of the walks, and in 36 % if the readings arrive earlier, so they
have also adapted to the timing of the simulator in which they were trained.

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
python scripts/overview_figure/draw.py               # the figure of the method, needs lualatex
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
