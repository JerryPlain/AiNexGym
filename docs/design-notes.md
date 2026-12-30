# Design notes: from v1 to v2

The policy that AiNexGym ships and shows everywhere is called **v2** in the code. This page compares it with **v1**,
an earlier policy that stays in the repository as a baseline, and explains the reasoning behind each design choice:
what goes wrong without it, why, and what the difference measures.

[Back to the README](../README.md) &nbsp;·&nbsp; [v1 against v2](#v1-against-v2) &nbsp;·&nbsp; [The ten problems](#the-ten-problems-and-their-solutions) &nbsp;·&nbsp; [The v1 release](#the-v1-release)

## v1 against v2

Both policies run the same tests, each in the simulator it was trained in, with domain randomisation off:
disturbances come only from the tests. v2 is the mean of three training seeds.

<p align="center"><img src="demo/clips/v1_vs_v2.gif" width="85%" alt="v1 and v2 asked to walk straight"></p>

<p align="center"><img src="assets/compare_main.png" width="100%" alt="Straight walking paths and fall rates of v1 and v2"></p>

<sub>(a) 20 s of walking at 0.15 m/s with the same outer heading loop for both (v2: three seeds). (b)-(c) Share of
16 robots that fall in 10 s of walking, pushed at 3 s and 6 s, for every push speed and ground friction.</sub>

| test | v1 | v2 |
|---|:---:|:---:|
| heading error after 20 s straight walk (deg) &darr; | 122.5 | **2.1 &plusmn; 1.4** |
| sideways drift after 20 s (m) &darr; | 0.40 | **0.17 &plusmn; 0.09** |
| distance walked in 20 s (m), 3 m asked &uarr; | -0.27 | **2.68 &plusmn; 0.02** |
| forward-speed error, 0.05-0.25 m/s (%) &darr; | **8.5** | 13.5 &plusmn; 0.8 |
| turn-rate tracking at &plusmn;0.4 rad/s (%) &uarr; | -3 | **76 &plusmn; 3** |
| falls under pushes and low friction (%) &darr; | 28 | **0** |
| knee ahead of the hip-ankle line (mm) &uarr; | -43 | **+41** |
| leg torque at its limit (%) &darr; | 92 | **11 &plusmn; 1** |
| actions beyond the clip (%) &darr; | 90 | **0** |
| cost of transport &darr; | 15.8 | **5.7 &plusmn; 0.3** |
| peak foot impact (body weights) &darr; | **2.5** | 4.6 &plusmn; 2.0 |
| foot contacts matching the gait clock (%) &uarr; | 81 | **93** |

**What this says.** v2 walks where it is told: it holds a heading over 20 s, turns on command and does not fall
under any push and friction tested, while v1 circles back behind its start, ignores turn commands and falls in about
half of the walks as soon as a push reaches 0.2 m/s, on every floor. v2 also walks on forward-bending knees, with an
eighth of v1's torque saturation and a third of its energy per metre. Two numbers get worse: v2 tracks the commanded
speed less precisely (13.5 % against 8.5 %), and it lands harder.

**Two corrections (December 2026).** An earlier version of this page said that v1 falls in 56 % of the walks, on every
slippery floor. The test had lowered the friction of every part of the robot, also of those that rub against each other
inside v1's hip (problem 1 below), and it was this that made it fall. The test now changes the ground and the soles
only. The page also gave the time at the torque limit as 57 % for v1 and 10 % for v2: it had read the sum of all
forces on a joint, not the torque of its motor.

## The ten problems and their solutions

v1 tracked forward speed and nothing else well. Tracing its failures back gave ten problems in six places, from
the simulated robot to the training loop. Each place is explained below in the same order: what v1 did, why that
fails (with the formula), what v2 does, and the measurement that shows the difference.

The four ablations of the [README](../README.md#what-each-design-choice-is-worth) each train v2 again with one
group switched back to v1: the robot and motor model (problems 1-3), the reward and command design (4-7), turning
and heading commands (5 alone) and randomisation (8). The training pipeline (9, 10) stays the same in all of them.

| | dimension | v1 problem | v2 fix | measured, v1 &rarr; v2 |
|:---:|---|---|---|---|
| A | [robot model](#a-robot-model-simulate-the-robot-that-exists) (1, 2) | hidden hip parts collide at rest; knees can bend backwards | no collision on hidden parts; anatomical joint limits | knee &minus;43 &rarr; +41 mm |
| B | [actuator](#b-actuator-a-joint-is-a-spring-not-a-switch) (3) | PD torque saturates beyond 1.1&deg; of error | linear up to 7.6&deg; | torque at limit 92 &rarr; 11 % |
| C | [reward](#c-reward-every-term-must-have-a-slope) (4, 6, 7) | flat tracking kernels; stance contradicts the height target; gait reference ignored | Gaussian kernels; bent stance; gait terms weighted | gait-reference error 1.99 &rarr; 0.17 rad |
| D | [commands](#d-commands-the-policy-only-learns-inputs-that-vary) (5) | yaw-rate command always zero | yaw-rate commands and heading hold | turn tracking &minus;3 &rarr; 76 % |
| E | [robustness](#e-robustness-train-on-every-robot-and-floor-it-may-meet) (8) | one robot, one floor | randomised friction, mass, motors, latency, noise, pushes | falls 28 &rarr; 0 % |
| F | [training pipeline](#f-training-pipeline-the-learner-must-see-correct-data) (9, 10) | one reset corrupts every robot; exploration noise 5.9&times; the action range | per-robot resets; bounded actions | actions beyond the clip 90 &rarr; 0 % |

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
knee): v1 &minus;43 mm, v2 +41 mm.

### B. Actuator: a joint is a spring, not a switch

**3.** Both versions drive each leg joint with a PD law limited by the motor torque:

```math
\tau = \mathrm{clip}\!\big(k_p (q^* - q) - k_d\, \dot q,\ -\tau_\text{max},\ \tau_\text{max}\big).
```

The law behaves as a spring and a damper only while neither term alone reaches the torque limit, that is for
errors below $`\tau_\text{max} / k_p`$ and joint speeds below $`\tau_\text{max} / k_d`$:

| | $`k_p`$ (N&middot;m/rad) | $`k_d`$ (N&middot;m&middot;s/rad) | $`\tau_\text{max}`$ (N&middot;m) | spring linear up to $`\tau_\text{max}/k_p`$ | damper linear up to $`\tau_\text{max}/k_d`$ | torque at its limit |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| v1 | 300 | 20 | 6 | 0.020 rad = 1.1&deg; | 0.3 rad/s | 92 % of the time |
| v2 | 30 | 1 | 4 | 0.133 rad = 7.6&deg; | 4 rad/s | 11 % |

With 1.1&deg; of linear range, any real tracking error saturates the motor, so a v1 joint switches between
&plusmn;6 N&middot;m. Damping alone saturates it at 0.3 rad/s, while v1's own gait reference (C) swings the hip at
up to $`1.5 A \cdot 2\pi / T = 4.7`$ rad/s. The policy therefore controls a bang-bang actuator, unlike the servo it
stands for. v1 used the simulator's position control at 100 Hz; v2 computes the PD law itself and applies it as a
torque twice per policy step (physics at 200 Hz, policy at 100 Hz). Its damper stays linear up to 4 rad/s, above
the 2.8 rad/s peak of the v2 reference swing, and training randomises $`k_p`$, $`k_d`$ and $`\tau_\text{max}`$
around these values (E).

*Evidence.* Cost of transport, $`\text{CoT} = \sum_j |\tau_j \dot q_j| \,/\, (m g v)`$: 15.8 &rarr; 5.7.
v2 without the physics fixes (1-3): torque at its limit 92 % of the time (v2: 11 %), speed error 33.8 % (13.5 %), turn
tracking 40 % (76 %), cost of transport 17.4 (5.7). It hardly falls more often, 3 times in 1200 walks (0): the
randomisation (8), which it keeps, takes care of that.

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

*Evidence.* Feet in contact exactly when the clock says stance: 81 &rarr; 93 %. v2 without the reward and command
fixes (4-7): turn tracking 3 % (v2: 76 %), heading error 65&deg; &plusmn; 53&deg; (2.1&deg;), knee +25 mm (+41 mm), torque
at its limit 92 % of the time (11 %).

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

*Evidence.* Falls under pushes and low friction: 28 % &rarr; 0 %. v2 without randomisation (8): 13 % fall,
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
nothing, so nothing holds $`\mu`$ inside it either: 90 % of v1's deterministic outputs lie beyond the clip. v2
bounds the actions explicitly,

```math
r_\text{action limit} = -\sum_j \max\big(|a_j| - c,\ 0\big)^2, \qquad c = 4,
```

starts from $`\sigma = 0.5`$ (0.125 rad at $`s = 0.25`$) with half the entropy bonus (0.01 &rarr; 0.005), updates on
4 mini-batches of 49,152 samples instead of 512 of 768, and trains one fixed configuration from scratch for 3000
iterations with three seeds. The released v2 policy ends at $`\bar\sigma = 0.33`$ (0.08 rad).

*Evidence.* Actions beyond the clip: 90 % &rarr; 0 %. The three seeds agree closely (heading error
2.1&deg; &plusmn; 1.4&deg;, speed error 13.5 % &plusmn; 0.8 %).

**Takeaway.** Most of v1's problems were not in the learning algorithm. They sat in the robot model, the actuator
and how the task was posed (A-D): fixing those turns speed tracking into walking. Randomisation (E) makes the walk
survive a push, and a correct pipeline (F) makes the training trustworthy.

## The v1 release

`checkpoints/ainex_walk/model_1900.pt` is the original policy: k<sub>p</sub> 300 position control, a straight-leg
default, forward-speed commands only and no randomisation, trained in two resumed runs. The figures below
describe it. `--variant v1` reproduces its simulator exactly, so it can be watched next to v2:

```bash
python scripts/play.py --vel 0.15 --variant v1
python scripts/measure_fixes.py --variant v1          # rest forces, stance height, reward shares
python scripts/measure_fixes.py --variant v2
```

<p align="center"><img src="assets/gait.png" width="100%" alt="v1 gait at 0.2 m/s"></p>
<p align="center"><img src="assets/evaluation.png" width="45%" alt="v1 speed tracking">&nbsp;<img src="assets/training.png" width="52%" alt="v1 training curves"></p>
