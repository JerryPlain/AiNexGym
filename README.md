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

<sub>100 robots run the v2 policy in one Genesis scene; the camera dives down to one of them as it walks, turns,
takes a sideways push (2&times; slow motion) and stops. <a href="https://jerryplain.github.io/AiNexGym/">Full-resolution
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

| variant | heading error<br>(deg) &darr; | speed error<br>(%) &darr; | turn tracking<br>(%) &uarr; | falls<br>(%) &darr; | torque at<br>limit (%) &darr; | cost of<br>transport &darr; |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **v2** (all fixes) | 2.1&nbsp;&plusmn;&nbsp;1.4 | 13.5&nbsp;&plusmn;&nbsp;0.8 | 76&nbsp;&plusmn;&nbsp;3 | 0 | 10&nbsp;&plusmn;&nbsp;1 | 5.8&nbsp;&plusmn;&nbsp;0.4 |
| &minus; physics fixes (1-3) | 1.6&nbsp;&plusmn;&nbsp;0.3 | 33.8&nbsp;&plusmn;&nbsp;6.8 | 40&nbsp;&plusmn;&nbsp;3 | 14&nbsp;&plusmn;&nbsp;4 | 60&nbsp;&plusmn;&nbsp;1 | 17.0&nbsp;&plusmn;&nbsp;1.3 |
| &minus; reward / command fixes (4-7) | 65.2&nbsp;&plusmn;&nbsp;53.1 | 37.2&nbsp;&plusmn;&nbsp;4.9<sup>*</sup> | 3&nbsp;&plusmn;&nbsp;9 | 4&nbsp;&plusmn;&nbsp;1 | 39&nbsp;&plusmn;&nbsp;4 | 8.1&nbsp;&plusmn;&nbsp;0.4 |
| &minus; heading control (5) | 14.6&nbsp;&plusmn;&nbsp;6.3 | 9.1&nbsp;&plusmn;&nbsp;0.7 | 0 | 0&nbsp;&plusmn;&nbsp;1 | 10&nbsp;&plusmn;&nbsp;1 | 5.6&nbsp;&plusmn;&nbsp;0.2 |
| &minus; randomisation (8) | 1.6&nbsp;&plusmn;&nbsp;0.8 | 10.7&nbsp;&plusmn;&nbsp;1.5 | 85&nbsp;&plusmn;&nbsp;5 | 13&nbsp;&plusmn;&nbsp;5 | 13 | 6.3&nbsp;&plusmn;&nbsp;0.2 |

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

v1 tracked forward speed and nothing else well. Tracing its failures back gave ten problems in six places, from
the simulated robot to the training loop. Each place is explained below in the same order: what v1 did, why that
fails (with the formula), what v2 does, and the measurement that shows the difference. Problem numbers match the
ablation groups above.

| | dimension | v1 problem | v2 fix | measured, v1 &rarr; v2 |
|:---:|---|---|---|---|
| A | [robot model](#a-robot-model-simulate-the-robot-that-exists) (1, 2) | hidden hip parts collide at rest; knees can bend backwards | no collision on hidden parts; anatomical joint limits | knee &minus;42 &rarr; +41 mm |
| B | [actuator](#b-actuator-a-joint-is-a-spring-not-a-switch) (3) | PD torque saturates beyond 1.1&deg; of error | linear up to 7.6&deg; | torque at limit 57 &rarr; 10 % |
| C | [reward](#c-reward-every-term-must-have-a-slope) (4, 6, 7) | flat tracking kernels; stance contradicts the height target; gait reference ignored | Gaussian kernels; bent stance; gait terms weighted | gait-reference error 1.99 &rarr; 0.17 rad |
| D | [commands](#d-commands-the-policy-only-learns-inputs-that-vary) (5) | yaw-rate command always zero | yaw-rate commands and heading hold | turn tracking &minus;3 &rarr; 76 % |
| E | [robustness](#e-robustness-train-on-every-robot-and-floor-it-may-meet) (8) | one robot, one floor | randomised friction, mass, motors, latency, noise, pushes | falls 56 &rarr; 0 % |
| F | [training pipeline](#f-training-pipeline-the-learner-must-see-correct-data) (9, 10) | one reset corrupts every robot; exploration noise 5.9&times; the action range | per-robot resets; bounded actions | actions beyond the clip 89 &rarr; 0 % |

Notation: $`q`$ joint angle, $`q_0`$ default pose, $`q^*`$ joint target, $`\tau`$ torque, $`\mathbf v`$ torso velocity,
$`\omega`$ yaw rate, a star marks a command. Reward weights are given as configured; v2 multiplies all of them by
the control period $`\Delta t = 0.01`$ s, which rescales the return but not the balance between terms. Rest forces,
stance heights and reward shares come from `scripts/measure_fixes.py`; everything else from `scripts/compare.py`.

### A. Robot model: simulate the robot that exists

**1. Hidden parts collided with each other.** The hip yaw and hip roll links sit inside the hip, between the
torso and the thigh. Their convex collision hulls overlap the hip-pitch link at the zero pose, so in v1 the
contact solver pushes them apart at every step, even on a robot standing still:

```math
F_\text{right hip} = 4872\ \text{N}, \qquad F_\text{left hip} = 1963\ \text{N}, \qquad
m g = 2.35\ \text{kg} \times 9.81\ \text{m/s}^2 = 23\ \text{N}.
```

That is about 210 body weights acting inside the robot. These links never touch the outside world, so v2 removes
their collision shapes; at rest only the feet are in contact. (v2 also fits the foot contact box to the sole
plate of the mesh, 13.5 &times; 7.6 cm instead of 12 &times; 8 cm.)

**2. Knees could bend backwards.** Every v1 leg joint had the full travel of the servo, $`q \in [-2.09, 2.09]`$
rad (&plusmn;120&deg;), so a knee bent backwards cost the same as one bent forwards, and v1 learned to walk on
backward knees. v2 uses anatomical ranges (left leg in rad; the right leg's axes are mirrored):

| joint | hip yaw | hip roll | hip pitch | knee | ankle pitch | ankle roll |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| v1 | &plusmn;2.09 | &plusmn;2.09 | &plusmn;2.09 | &plusmn;2.09 | &plusmn;2.09 | &plusmn;2.09 |
| v2 | &plusmn;0.6 | &plusmn;0.5 | [&minus;1.6, 0.6] | [&minus;0.05, 2.0] | [&minus;0.8, 1.2] | &plusmn;0.5 |

and penalises the outer 10 % of each range, so the policy learns to stay clear of the hard stop:

```math
r_\text{limits} = -10 \sum_{j} \Big[ \max\big(q_j^\text{lo} - q_j,\ 0\big) + \max\big(q_j - q_j^\text{hi},\ 0\big) \Big],
\qquad [q_j^\text{lo},\, q_j^\text{hi}] = \text{central 90 \% of the range of joint } j.
```

*Evidence.* Knee position relative to the straight line from hip to ankle, positive in front (as in a human
knee): v1 &minus;42 mm, v2 +41 mm.

### B. Actuator: a joint is a spring, not a switch

**3.** Both versions drive each leg joint with a PD law limited by the motor torque:

```math
\tau = \mathrm{clip}\!\big(k_p (q^* - q) - k_d\, \dot q,\ -\tau_\text{max},\ \tau_\text{max}\big).
```

The law behaves as a spring and a damper only while neither term alone reaches the torque limit, that is for
errors below $`\tau_\text{max} / k_p`$ and joint speeds below $`\tau_\text{max} / k_d`$:

| | $`k_p`$ (N&middot;m/rad) | $`k_d`$ (N&middot;m&middot;s/rad) | $`\tau_\text{max}`$ (N&middot;m) | spring linear up to $`\tau_\text{max}/k_p`$ | damper linear up to $`\tau_\text{max}/k_d`$ | torque at its limit |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| v1 | 300 | 20 | 6 | 0.020 rad = 1.1&deg; | 0.3 rad/s | 57 % of the time |
| v2 | 30 | 1 | 4 | 0.133 rad = 7.6&deg; | 4 rad/s | 10 % |

With 1.1&deg; of linear range, any real tracking error saturates the motor, so a v1 joint switches between
&plusmn;6 N&middot;m. Damping alone saturates it at 0.3 rad/s, while v1's own gait reference (C) swings the hip at
up to $`1.5 A \cdot 2\pi / T = 4.7`$ rad/s. The policy therefore controls a bang-bang actuator, unlike the servo it
stands for. v1 used the simulator's position control at 100 Hz; v2 computes the PD law itself and applies it as a
torque twice per policy step (physics at 200 Hz, policy at 100 Hz). Its damper stays linear up to 4 rad/s, above
the 2.8 rad/s peak of the v2 reference swing, and training randomises $`k_p`$, $`k_d`$ and $`\tau_\text{max}`$
around these values (E).

*Evidence.* Cost of transport, $`\text{CoT} = \sum_j |\tau_j \dot q_j| \,/\, (m g v)`$: 15.7 &rarr; 5.8.
v2 without the physics fixes (1-3): torque at its limit 60 % of the time, speed error 33.8 % (v2: 13.5 %), turn
tracking 40 % (76 %), falls 14 % (0 %), cost of transport 17.0 (5.8).

### C. Reward: every term must have a slope

PPO improves the policy along the gradient of the expected reward. A term that is flat where the policy
operates contributes no gradient, whatever its weight.

**4. Tracking kernels.** v1 scores velocity tracking with

```math
r_v^\text{v1} = \exp\!\Big(-300\, \frac{\lVert \mathbf v^*_{xy} - \mathbf v_{xy} \rVert^2}{\lVert \mathbf v^*_{xy} \rVert + 0.05}\Big),
\qquad
r_\omega^\text{v1} = \exp\!\Big(-30\, \frac{(\omega^* - \omega)^2}{|\omega^*| + 0.02}\Big).
```

Every v1 command had $`\omega^* = 0`$ (D), so the yaw term is $`r_\omega = \exp(-1500\,\omega^2)`$, which falls below
1 % at $`|\omega| = 0.055`$ rad/s (3&deg;/s). Asked to walk straight, v1 turns at $`\omega = 0.36`$ rad/s, where

```math
r_\omega = e^{-1500 \cdot 0.36^2} = e^{-191} \approx 10^{-83}, \qquad
\frac{\partial r_\omega}{\partial \omega} = -3000\, \omega\, r_\omega \approx 0 .
```

Turning at 0.1 rad/s or at 0.36 rad/s earns exactly the same, so nothing pulls the policy back to straight.
The linear kernel is as narrow: at 0.15 m/s it halves at an error of 2.1 cm/s. v2 uses Gaussian kernels as
wide as the commands they score:

```math
r_v^\text{v2} = \exp\!\big(-\lVert \mathbf v^*_{xy} - \mathbf v_{xy} \rVert^2 / \sigma_v^2\big),\ \ \sigma_v = 0.1\ \text{m/s};
\qquad
r_\omega^\text{v2} = \exp\!\big(-(\omega^* - \omega)^2 / \sigma_\omega^2\big),\ \ \sigma_\omega = 0.5\ \text{rad/s}.
```

They halve at an error of $`\sigma\sqrt{\ln 2}`$, 8.3 cm/s and 0.42 rad/s. At v1's spin,
$`r_\omega^\text{v2} = e^{-0.36^2/0.25} = 0.60`$, with a clear slope towards $`\omega = 0`$.

**6. Default stance.** The policy outputs offsets around the default pose,
$`q^* = q_0 + s\, \mathrm{clip}(a, -c, c)`$. v1 used straight legs, $`q_0 = 0`$, which puts the torso at 23.3 cm,
but its height reward

```math
r_h = \exp\big(-100\, |h - h^*|\big), \qquad h^* = 0.20\ \text{m},
```

is only $`e^{-3.3} = 0.04`$ there. Earning it means crouching 3.3 cm away from $`q_0`$, which the gait-reference and
posture terms (both measured from $`q_0`$) penalise: two terms disagree at every step. v2 makes the crouch the
default: a bent, flat-foot stance

```math
q_0:\quad \theta_\text{hip pitch} = -\kappa/2,\quad \theta_\text{knee} = \kappa,\quad \theta_\text{ankle pitch} = \kappa/2,
\qquad \kappa = 0.8\ \text{rad},
```

puts the torso at 22.0 cm, and $`h^* = 0.22`$ m, so $`r_h = 1`$ at rest. The action mapping changes from
$`s = 1, c = 1`$ to $`s = 0.25, c = 4`$: the same reach of &plusmn;1 rad around $`q_0`$, with one unit of policy
output worth 0.25 rad instead of 1 rad.

**7. Gait reference.** A gait clock with period $`T = 1`$ s says which foot should be in the air,

```math
s(t) = \sin(2\pi t / T): \quad \text{left foot swings while } s < 0,\ \text{right foot while } s > 0,\ \text{both stand while } |s| < 0.1,
```

and a reference swing for the leg in the air (left leg; the right uses $`\max(s, 0)`$):

```math
\Delta q^\text{ref}_\text{hip} = 1.5\,A \min(s, 0), \qquad
\Delta q^\text{ref}_\text{knee} = -A \min(s, 0), \qquad
\underbrace{\Delta q^\text{ref}_\text{ankle} = \Delta q^\text{ref}_\text{hip} + \Delta q^\text{ref}_\text{knee}}_{\text{v2 only: the swing foot stays level}},
```

with $`A = 0.5`$ rad in v1 and 0.3 rad in v2. Following it is rewarded with

```math
r_\text{ref} = \exp(-2 \lVert \mathbf e \rVert) - 0.2 \min(\lVert \mathbf e \rVert,\ 0.5), \qquad
\mathbf e = \mathbf q - \mathbf q_0 - \mathbf q^\text{ref}.
```

The trained v1 policy is on average $`\lVert \mathbf e \rVert = 1.99`$ rad away from the reference. There both parts
of $`r_\text{ref}`$ are saturated ($`e^{-4} \approx 0.02`$, and the clamp at 0.5), so the term is a constant
$`\approx -0.08`$ with no slope. Its weight was also small: 0.1, against 0.5 + 0.4 for velocity tracking. v2 raises
the gait weights (following the reference 0.1 &rarr; 1.6, feet in contact on the clock 0.03 &rarr; 1.2, swing
clearance 0.01 &rarr; 1.0), gives a zero command its own reference (no swing, both feet down), corrects the
clearance target for the 2.3 cm between foot link and sole (0.04 &rarr; 0.053 m), and adds small penalties on
action changes, torques, joint velocities and accelerations. Share of each group in the total |reward| of the
trained policy, under training conditions:

| | gait terms | of which: follow the reference | velocity tracking | posture | regularisation | mean $`\lVert \mathbf e \rVert`$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| v1 | 17.8 % | 1.4 % | 50.6 % | 30.2 % | 1.4 % | 1.99 rad |
| v2 | 45.9 % | 15.6 % | 31.7 % | 19.6 % | 2.8 % | 0.17 rad |

*Evidence.* Feet in contact exactly when the clock says stance: 75 &rarr; 93 %. v2 without the reward and command
fixes (4-7): turn tracking 3 % (v2: 76 %), heading error 65&deg; &plusmn; 53&deg; (2.1&deg;), knee +25 mm (+41 mm).

### D. Commands: the policy only learns inputs that vary

**5.** v1 drew a command every 3 s from

```math
v_x \sim \mathcal U[-0.05,\ 0.3]\ \text{m/s}, \qquad v_y \sim \mathcal U[-0.01,\ 0.01]\ \text{m/s}, \qquad \omega^* = 0 .
```

The yaw-rate input of the network was the constant 0 during all of training, so its weights never learned what
the input means. Asked for $`\omega^* = -0.4,\ 0,\ +0.4`$ rad/s, v1 turns at $`+0.40,\ +0.36,\ +0.38`$ rad/s.
(Its top speed of 0.3 m/s is also above the real robot's, about 0.21 m/s.) v2 draws

```math
v_x \sim \mathcal U[-0.1,\ 0.25], \qquad v_y \sim \mathcal U[-0.05,\ 0.05], \qquad \omega^* \sim \mathcal U[-0.5,\ 0.5],
```

sets linear commands under 3 cm/s to zero, gives 10 % of the robots a stand command, and puts half of them in
heading mode, where a target heading $`\psi^* \sim \mathcal U[-\pi, \pi]`$ becomes a yaw-rate command at every step:

```math
\omega^*_t = \mathrm{clip}\!\big(0.5\ \mathrm{wrap}(\psi^* - \psi_t),\ -0.5,\ 0.5\big).
```

This is the loop that keeps the robot straight at test time (both policies get it in the comparison), so v2 is
trained in the closed loop it runs in.

*Evidence.* Turn tracking (measured over commanded yaw rate, at &plusmn;0.4 rad/s): &minus;3 % &rarr; 76 %.
Heading error after 20 s of walking straight: 122.5&deg; &rarr; 2.1&deg;. v2 without heading control (5): turn
tracking 0 %, heading error 14.6&deg; &plusmn; 6.3&deg;.

### E. Robustness: train on every robot and floor it may meet

**8.** v1 trained one robot on one floor. v2 draws, for every robot and episode:

| quantity | v2 training distribution |
|---|---|
| ground friction $`\mu`$ | $`\mathcal U[0.3,\ 1.2]`$ |
| mass added to the torso | $`\mathcal U[-0.2,\ 0.3]`$ kg (robot: 2.35 kg) |
| PD gains $`k_p`$, $`k_d`$ | each &times; $`\mathcal U[0.8,\ 1.2]`$ |
| motor strength $`\tau_\text{max}`$ | &times; $`\mathcal U[0.85,\ 1.15]`$ |
| action latency | half the robots execute $`a_{t-1}`$ instead of $`a_t`$ (10 ms late) |
| pushes | every 4 s, $`\Delta \mathbf v_{xy} \sim \mathcal U[-0.3,\ 0.3]^2`$ m/s |
| sensor noise, uniform | $`\omega`$ &plusmn;0.2 rad/s, gravity &plusmn;0.05, $`q`$ &plusmn;0.01 rad, $`\dot q`$ &plusmn;1.5 rad/s |
| initial joint angles | $`q_0`$ &plusmn;0.05 rad |

The actor sees only the noisy sensors (61 values per frame, 5 frames). The critic, used only during training,
also sees the true torso velocity, the randomised parameters, the foot contacts and heights and the last push
(76 values per frame). With this asymmetric actor-critic the value estimate is not blurred by what the actor
cannot observe.

*Evidence.* Falls under pushes and low friction: 56 % &rarr; 0 %. v2 without randomisation (8): 13 % fall,
mostly at the strongest pushes, while tracking on the clean floor is slightly better (speed error 10.7 %, turn
tracking 85 %): that difference is the price of robustness.

### F. Training pipeline: the learner must see correct data

**9. Resets.** When any robot reset, v1 zeroed the previous-step buffers of every robot: torso velocity
$`\mathbf v_{t-1}`$, joint velocities, torques and foot contacts. Training runs $`N = 4096`$ robots whose episodes of
$`T = 1000`$ steps start at random points, so about $`N/T = 4.1`$ robots time out at every step, more with falls.
A step without any reset has probability $`e^{-4.1} \approx 2`$ %. At nearly every step, then, every robot
computed its acceleration reward against $`\mathbf v_{t-1} = 0`$:

```math
r_\text{acc} = \exp\big(-3 \lVert \mathbf v_{t-1} - \mathbf v_t \rVert\big)
\quad \xrightarrow{\ \mathbf v_{t-1} = 0\ } \quad
\exp\big(-3 \lVert \mathbf v_t \rVert\big),
```

a penalty on walking speed instead of on acceleration. The air-time reward lost its foot-contact history in the
same way, and the 5-frame observation history of a robot that reset kept four frames from its previous episode,
often a fall. v2 clears these buffers for the robots that reset only, and fills their history with the first
frame of the new episode.

**10. Exploration and the action clip.** PPO explores by sampling $`a \sim \mathcal N(\mu, \sigma^2)`$, and the
robot executes $`\mathrm{clip}(a, -c, c)`$. v1 started at $`\sigma = 1 = c`$ and was trained in two resumed
runs; its released checkpoint has $`\bar\sigma = 5.9`$ (mean over the 12 joints). With $`\sigma \gg c`$ the executed
action hardly depends on $`\mu`$. Its sensitivity is the probability of landing inside the clip, which at
$`\mu = 0`$ is

```math
\frac{\partial\, \mathbb E\big[\mathrm{clip}(a, -c, c)\big]}{\partial \mu} = P\big(|a| < c\big)
= 2\,\Phi\!\Big(\frac{c}{\sigma}\Big) - 1 = 2\,\Phi\!\Big(\frac{1}{5.9}\Big) - 1 \approx 0.14,
```

with $`\Phi`$ the standard normal CDF: 86 % of exploratory actions hit the clip, which makes exploration bang-bang. Outputs beyond the clip change
nothing, so nothing holds $`\mu`$ inside it either: 89 % of v1's deterministic outputs lie beyond the clip. v2
bounds the actions explicitly,

```math
r_\text{action limit} = -\sum_j \max\big(|a_j| - c,\ 0\big)^2, \qquad c = 4,
```

starts from $`\sigma = 0.5`$ (0.125 rad at $`s = 0.25`$) with half the entropy bonus (0.01 &rarr; 0.005), updates on
4 mini-batches of 49,152 samples instead of 512 of 768, and trains one fixed configuration from scratch for 3000
iterations with three seeds. The released v2 policy ends at $`\bar\sigma = 0.33`$ (0.08 rad).

*Evidence.* Actions beyond the clip: 89 % &rarr; 0 %. The three seeds agree closely (heading error
2.1&deg; &plusmn; 1.4&deg;, speed error 13.5 % &plusmn; 0.8 %).

**Takeaway.** Most of v1's problems were not in the learning algorithm. They sat in the robot model, the actuator
and how the task was posed (A-D): fixing those turns speed tracking into walking. Randomisation (E) makes the walk
survive a push, and a correct pipeline (F) makes the training trustworthy.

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
python scripts/measure_fixes.py --variant v1          # rest forces, stance height, reward shares ("What changed")
python scripts/measure_fixes.py --variant v2
python scripts/build_page_section.py                  # copy "What changed" from this README into the web page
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

## Citation

If you use AiNexGym or build on its ideas, please cite it:

```bibtex
@misc{zhou2026ainexgym,
  author       = {Zhou, Shijie},
  title        = {{AiNexGym}: Reinforcement Learning for Humanoid Locomotion},
  year         = {2026},
  howpublished = {\url{https://github.com/JerryPlain/AiNexGym}},
  note         = {GitHub repository}
}
```

If you cite it, a ⭐ on this repository would be much appreciated. GitHub's **Cite this repository** button
(from [`CITATION.cff`](CITATION.cff)) gives the same reference in other formats.

## License

Apache 2.0, see [LICENSE](LICENSE). The AiNex robot description comes from
[Hiwonder/ainex](https://github.com/Hiwonder/ainex) (BSD) and the reward terms are adapted from
[Humanoid-Gym](https://github.com/roboterax/humanoid-gym) (BSD 3-Clause); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
