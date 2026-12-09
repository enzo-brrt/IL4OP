# Environments and scripts

Everything IL4OP adds on top of Isaac Lab lives here: the environments, and the scripts that
train, play and evaluate in them. Importing `isaaclab_experiments` registers every task in
gymnasium, so any task below can be passed to the scripts by name. Tasks from Isaac Lab itself
work in exactly the same way, which is how the navigation policy is trained.

> Start the scripts from the repository root -- `python isaaclab_experiments/<script>.py` --
> because they import `utils.launcher` relative to that directory.

## Scripts

| Script | What it does |
|---|---|
| `train_rsl_rl.py` | train a task with RSL-RL |
| `train_skrl.py` | train a task with skrl (torch or jax) |
| `play_rsl_rl.py` | replay a trained policy, report episode statistics, `--export` it to TorchScript/ONNX |
| `play_skrl.py` | the same for skrl agents |
| `planning.py` | run one planning experiment in the Anymal-C planning environment |
| `run_planning_experiments.py` | a batch of planning experiments with screen recording |

The scripts keep their scratch files -- Isaac Lab's log, the robots converted from URDF (B2, Go2W),
the terrain cache -- in `<tmp>/il4op-<user>`, not in the `/tmp/IsaacLab` and `/tmp/isaaclab` that
Isaac Lab uses by default: on a machine several people share, those belong to whoever made them first,
and anyone else's run stops with "Permission denied" (`paths.py`, `utils/launcher.py`).

Common options: `--headless`, `--num_envs`, `--max_iterations`, `--seed`; for the play scripts
`--checkpoint` (otherwise the latest run of the task), `--max_steps`, `--video`, `--real_time`.
`play_rsl_rl.py --checkpoint` also takes an exported `exported/policy.pt`, which is all a run
imported from elsewhere may have (`logs/rsl_rl/b2_blind_policy`); it is then run as it is, and
cannot be `--export`ed again.

To continue a training run, `train_rsl_rl.py --resume --experiment_name <experiment> --load_run <run folder>
--checkpoint 'model_<n>\.pt$'` loads the checkpoint with its optimizer and goes on counting from it;
`--max_iterations` is then the number of iterations to train *on top of* it, the run is written to a new
folder next to the old one, and the reward settings have to be the ones it was trained with.
`tools/slurm/submit.sh` asks for all of this and takes the settings from the run.

## Planning under uncertainty

`anymal_c_planning/` is the environment the planning algorithms are measured in: an Anymal-C on
a terrain with obstacles, driven by a high-level navigation policy, with the planner choosing
where to go. **It evaluates planners; it does not train anything.**

| Task | Decision and world model |
|---|---|
| `Anymal-C-Planning-v0` | discrete -- `astar`, `despot`, `ibpomcp`, `pomcp`, `tbrhopomcp` |
| `Continuous-Anymal-C-Planning-v0` | continuous -- `pomcpdpw`, `pomcpow`, `pftdpw` |

The planner and its parameters are chosen in `anymal_c_planning/agents/planning_cfg.py`; the
environment itself is assembled from the configuration modules in `anymal_c_planning/configs/`
(scene, terrain, observations, actions, rewards, events, terminations).

Two policies drive the robot, and neither is trained by these tasks:

- the **high-level navigation** policy, `policies/anymal_c_navigation.jit.pt`, which turns a
  goal into a velocity command;
- the **low-level locomotion** policy, Isaac Lab's blind Anymal-C policy, pulled from the asset
  server at run time.

To retrain the navigation policy, train Isaac Lab's navigation task and convert the result to
the TorchScript file this environment loads:

```bash
python isaaclab_experiments/train_skrl.py --task Isaac-Navigation-Flat-Anymal-C-v0 --headless
python isaaclab_experiments/policies/convert_pt2jit.py --headless \
    --task Isaac-Navigation-Flat-Anymal-C-v0 \
    --checkpoint logs/skrl/<run>/checkpoints/best_agent.pt
```

The converter traces the skrl PPO policy, writes `policy.jit.pt` in the working directory and
checks its output against the original agent. Copy it over
`policies/anymal_c_navigation.jit.pt` to put it to use; its observation layout has to match
what the planning environment feeds it.

## Legged locomotion

Four task packages, all velocity-tracking on flat and rough terrain, trained with RSL-RL. Each
one also registers a `-Play-v0` variant with fewer environments (and, for the Go1 and Go2W, no
randomization).

### Unitree Go1

`go1_locomotion/` is a standalone copy of Isaac Lab's Go1 velocity task -- base configuration,
MDP terms and agent configs -- so it can be changed without touching the vendored Isaac Lab.
Beyond the original it adds gait-quality and hardware-safety terms: a minimum stance width, a
swing-time reward that pays for lifting a foot, penalties on joint-velocity and torque limits,
and a tip-over termination.

| Task | |
|---|---|
| `IL4OP-Velocity-Flat-Unitree-Go1-v0` | flat terrain |
| `IL4OP-Velocity-Rough-Unitree-Go1-v0` | rough terrain with curriculum |

These are the baseline of the ablation below; the other variants of this package differ from them in
exactly one or two switches.

It is also set up to be deployed rather than only trained, which is what the settings
at the top of `rough_env_cfg.py` and `velocity_env_cfg.py` are about:

| | |
|---|---|
| `STAND_POSE`, `STAND_HEIGHT` | the policy is trained around the pose the robot is stood up in -- the thigh and calf angles of the built-in controller, 0.329 m of ride height -- and a reward holds that height while it walks, so the posture does not change hands at the hand-over |
| `OBSERVE_BASE_LIN_VEL` | off: a Go1 cannot measure its linear velocity, so the policy reads the 45 numbers it does have and the critic is given the true velocity instead (`obs_groups` in the agent config) |
| `ACTION_DELAY_STEPS` | the commanded targets reach the motors up to 10 ms late, drawn per robot, as they do over a real bus |
| `USE_SENSORS` | off: no height scanner, so the policy is blind to the terrain ahead, as the robot is |
| `FEET_AIR_TIME_WEIGHT` | the swing-time reward, 0.25. An option of the task, not of the ablation: 0 trains without it, and for one run `env.rewards.feet_air_time.weight=0.0` does the same without editing (`tools/slurm/submit.sh` asks) |
| `ACTUATOR_MODEL` | `"net"`: Isaac Lab's learned actuator network, fitted to a real Go1; `"pd"`: the ideal PD of `tools/sim2sim`, with randomized gains. The network damps joint velocities like `kd` 0.76 where the PD has 0.5, so the same policy moves its joints 20 - 25% faster on the PD |

Standing still is treated as a posture to hold rather than an absence of walking: the feet
all stay on the ground and the joints return to the nominal pose when there is nothing to
do, so the robot can be handed back to the controller from wherever it stops.

```bash
python isaaclab_experiments/train_rsl_rl.py --task IL4OP-Velocity-Rough-Unitree-Go1-v0 --headless
```

### Unitree Go1 with ContactNet: the ablation

**ContactNet** is a learned contact estimator (CNN and GRU over a 150-step window of 48 proprioceptive
channels) that returns a contact probability per foot, in the order `LF, RF, LH, RH`. Two proposals use
it, and each can be switched on or off independently:

| | |
|---|---|
| **CEP**, contact probability estimation | the four probabilities are **observed** by the policy (45 -> 49 inputs) |
| **CCR**, contact consistency reward | the policy is **rewarded** for agreeing with the simulated contacts: `1 - ¼ Σ|ĉᵢ - cᵢ|`, weight `0.05` |

Four tasks per terrain follow, all in `go1_locomotion/`:

| Variant | CEP | CCR | Task (`Rough`; `Flat` for flat terrain) | Policy inputs |
|---|:-:|:-:|---|:-:|
| baseline | | | `IL4OP-Velocity-Rough-Unitree-Go1-v0` | 45 |
| CEP | yes | | `IL4OP-Velocity-Rough-Unitree-Go1-CEP-v0` | 49 |
| CCR | | yes | `IL4OP-Velocity-Rough-Unitree-Go1-CCR-v0` | 45 |
| contact framework | yes | yes | `IL4OP-Velocity-Rough-Unitree-Go1-ContactFramework-v0` | 49 |

Each has a `-Play-v0` twin. The two switches are `cep` and `ccr` on `UnitreeGo1RoughEnvCfg`, and the
variants are subclasses that set them (`UnitreeGo1CEPRoughEnvCfg`, ...), which is how the PPO runners
`UnitreeGo1RoughPPORunnerCfg`, `UnitreeGo1CEPRoughPPORunnerCfg`, ... are laid out too. **Everything
else is shared** -- every reward weight, the randomization, the network and the PPO settings -- so a
difference between two variants is a difference in the switches and nothing else. Run the whole
ablation with one loop:

```bash
for variant in "" "-CEP" "-CCR" "-ContactFramework"; do
    python isaaclab_experiments/train_rsl_rl.py --task IL4OP-Velocity-Rough-Unitree-Go1${variant}-v0 --headless
done
```

Runs are logged under `logs/rsl_rl/unitree_go1_<variant>_<terrain>` (`unitree_go1_rough`,
`unitree_go1_cep_rough`, `unitree_go1_ccr_rough`, `unitree_go1_contact_framework_rough`), and each
run's `params/env.yaml` records the switches. A policy that observes the estimate (CEP, contact
framework) is exported and run in `tools/sim2sim` with `--obs_dim 49`; one that does not (baseline,
CCR) is the same 45-input policy -- CCR changes how it is trained, not what it reads, so it deploys
exactly like the baseline. `go1_locomotion/mdp/` holds the terms (`contact_probabilities`,
`contact_consistency`), and `contact_estimator.py` the estimator they share, which runs the network
once per step however many of them are on. `cnet.py` and `CNET.ckpt` are the network and its weights.

### Unitree Go2W

`go2w_locomotion/` needs [robot_lab](https://github.com/fan-ziqi/robot_lab) (`v2.3.2`) for the
Go2W description and the base wheeled-legged task. Without it these tasks are simply not
registered, and the scripts say so and carry on.

```bash
git clone --branch v2.3.2 https://github.com/fan-ziqi/robot_lab.git
pip install -e robot_lab/source/robot_lab --config-settings editable_mode=compat
```

| Task | |
|---|---|
| `IL4OP-Velocity-Flat-Unitree-Go2W-v0` | flat terrain |
| `IL4OP-Velocity-Rough-Unitree-Go2W-v0` | rough terrain with curriculum |
| `IL4OP-Velocity-Flat-Z-Unitree-Go2W-v0` | flat terrain with a commanded base height, 0.25 - 0.40 m |

The `Flat-Z` variant adds the `base_height` command to the observations and the
`base_height_penalty`, `go2w_joint_mirror` and `wheel_position_penalty` rewards (see
`go2w_locomotion/mdp/`).

### Unitree B2

`b2_locomotion/` is the blind velocity task of the B2 policy in `logs/rsl_rl/b2_blind_policy`, which
was trained in [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab): the same
observation, action, rewards, randomization and PPO settings, ported from the run's own
`params/velocity_env_cfg.py` and `params/env.yaml`. It needs robot_lab, like the Go2W tasks, for the
robot's description -- in every checkout and environment that trains it, the cluster's included
(`./setup.sh --with-robot-lab`): robot_lab is not part of the repository, so a fresh clone has
none, the B2 tasks are not registered, and the scripts stop saying so. `tools/slurm/submit.sh`
checks for it before it submits a Go2W or B2 job.

| Task | |
|---|---|
| `IL4OP-Velocity-Flat-Unitree-B2-v0` | flat floor: the task of the imported policy (experiment `unitree_b2_flat`) |
| `IL4OP-Velocity-Rough-Unitree-B2-v0` | the same policy on blind rough ground (flat patches and 1 - 6 cm roughness) with the terrain curriculum (`unitree_b2_rough`) |

The policy reads 45 numbers, all of them measured on the robot -- `base_ang_vel` x0.25,
`projected_gravity`, the command, `joint_pos_rel`, `joint_vel_rel` x0.05 and the last action -- with
the joints in the order of the SDK (FR, FL, RR, RL); it commands joint positions around the default
pose (0.125 rad per unit at the hips, 0.25 elsewhere) through an ideal PD at kp 160, kd 5, at 50 Hz.

What differs from the run, and why it does not change the policy:

- **The robot** is spawned from robot_lab's B2 URDF instead of the USD of unitree_rl_lab, which is a
  Git LFS file of Unitree's Hugging Face repository and not part of IL4OP. The USD is that URDF with
  its fixed links merged, and the two agree on every body: 74.6 kg in all, 41.4 kg of it the merged
  trunk (checked against the USD's physics layer). The actuators, the self-collision and the
  solver iterations are unitree_rl_lab's, not robot_lab's (`b2_locomotion/robot.py`).
- **Three reward terms** -- `base_height`, `feet_height`, `feet_slide` -- are named in the run's
  `env.yaml` with their parameters, but are not in the published unitree_rl_lab. They have the
  name and signature of robot_lab's terms of the same purpose and are copied from there
  (`b2_locomotion/mdp/rewards.py`); `joint_mirror` and `stand_still` are unitree_rl_lab's. The
  Gait run below came from the same copy of unitree_rl_lab, and its `rewards.py` has all three,
  different from robot_lab's: `feet_slide` is Isaac Lab's (the foot's speed over the ground, not
  against the trunk), and `base_height` and `feet_height` are not faded out as the robot tips over
  (`feet_height` also weighs the foot's vertical speed). Whether they had changed by then since the
  imported policy was trained is not known, so this task keeps robot_lab's.
- **The height scanner** the blind task kept in its scene without reading it is gone. The run's
  configuration file also holds a height-scan task and a teacher-student distillation; neither
  trained this policy, and neither is ported.

The imported policy, run in Isaac Lab on this task, stands at 0.512 m, holds its stance still at a
zero command and walks at 1.00 m/s on a 1 m/s command; in tools/sim2sim it stands at 0.513 m and
walks at 0.89 - 0.95 m/s (see the comparison in its README).

#### Training for the real robot

The two tasks above reproduce the imported policy and are kept as its baseline. To train a policy
for the robot, use the **Deploy** tasks (`b2_locomotion/deploy_env_cfg.py`). They keep everything
the robot runs -- the 45 observations and their scales, the action, the default pose, kp 160 / kd 5,
50 Hz -- so the policy deploys with unitree_rl_lab's code and passes tools/sim2sim's check unchanged,
and they train it against what the sim-to-sim study and the deployment code say the robot differs by:

| | imported task | Deploy tasks |
|---|---|---|
| rotor inertia | none | 0.05 - 0.15 kg m² (MuJoCo: 0.1, from Unitree's model) |
| action latency | none | 0 - 20 ms |
| trunk mass / CoM height | +0 - 3 kg / ±1 cm | -5 - +10 kg / ±3 cm |
| ground friction (static) | 0.8 - 1.0 | 0.4 - 1.2 |
| joint friction | 0.01 | 0 - 0.02 |
| pushes | ±0.5 m/s every 10 - 15 s | ±0.6 m/s every 8 - 12 s |
| episode ends | a joint past 90% of its range | also a tilt past 1 rad (the deployment's cut-out) or the trunk on the ground |
| standing commands | 2% | 10% |
| slow commands | under 1% of the draws below 0.25 | 20% of the draws: a walk of 0.1 - 0.4 m/s, a turn of 0.1 - 0.5 rad/s, or both |
| knee over 90% of its 14 rad/s | -0.1 | -1.0 |
| `feet_slide` | robot_lab's: a foot's speed relative to the trunk, which for a planted foot is the walking speed | `feet_slip`: the foot's own speed over the ground where it touches it |
| velocity tracking std | 0.5 m/s, 0.5 rad/s | 0.35, 0.35 |
| ride and foot heights | above z = 0 | above the feet on the ground, so they hold on slopes |
| network | bare | observation normalization, folded into the exported policy |

| Task | |
|---|---|
| `IL4OP-Velocity-Rough-Unitree-B2-Deploy-v0` | flat floor, 1 - 6 cm uneven ground and ramps up to 14°, with the curriculum (`unitree_b2_deploy_rough`) -- the one to train |
| `IL4OP-Velocity-Flat-Unitree-B2-Deploy-v0` | the same on a flat floor (`unitree_b2_deploy_flat`) |

**Slow commands.** On the robot the joystick is the command -- the stick's deflection times 1 m/s,
with a dead zone of 1% -- so every start and stop passes through the slow ones. Starting from a stand,
on the same commands in Isaac Lab and in MuJoCo (which agree):

| from a stand | first run (`logs/B2_deploy/first`) | second run (`logs/B2_deploy`) |
|---|---|---|
| forwards 0.2 m/s | stands, or shuffles at 0.04 | stands |
| forwards 0.25 m/s | steps in place, 0.07 - 0.09 m/s | walks, 0.20 - 0.23 |
| sideways 0.3 m/s (MuJoCo) | 0.26, drifting forwards; stands if it was turning before | walks, 0.30 |
| turn 0.2 rad/s | stands | stands |
| turn 0.3 rad/s | 0.13 - 0.14 rad/s | 0.15 - 0.16 |

The first run's rewards hardly asked it to walk slowly: robot_lab's `feet_slide` charges a planted
foot the walking speed, so it taxed walking, and with a tracking std of 0.5 standing still at
0.25 m/s lost 0.22 a second. The second run trained with `feet_slip` and a std of 0.35, and walks
from 0.25 m/s on -- but not below. There the rewards are no longer the reason: at 0.2 m/s standing
still earns 0.72 a second of tracking where walking would earn about 0.98, against 0.07 a second
more of the other terms (Deploy rewards, Isaac Lab). What is left is, most likely, that it never
practised: Isaac Lab draws each axis of the command uniformly over +-1, so a command smaller than 0.25 came
less than once in a hundred draws, and the nearest thing the policy knew was the 10% of robots told
to stand. The Deploy tasks now draw a slow command for 20% of the robots (`mdp/commands.py`), so
that 8% of the commands are between 0.01 and 0.25 (and 8% are zero) and 21% between 0.01 and 0.4.
Not yet confirmed by a run trained with it; check a run with `evaluate.py --robot b2
--detail` (`fwd0.25`, `yaw0.3`) and, for a stand-to-walk start, drive it slowly in the viewer.

Their `-Play-v0` twins drop every randomization, the noise, the pushes and the latency, and give each
joint the 0.1 kg m² of the MuJoCo model, so `play_rsl_rl.py` on them shows what tools/sim2sim should
show. On an RTX 5070 Ti the rough task runs at about 4 s an iteration with 4096 robots (7.3 GB), so the
default 20000 iterations take about a day; `tools/slurm/submit.sh` offers both tasks and resumes them.

```bash
python isaaclab_experiments/train_rsl_rl.py --task IL4OP-Velocity-Rough-Unitree-B2-Deploy-v0 --headless
python isaaclab_experiments/play_rsl_rl.py --task IL4OP-Velocity-Rough-Unitree-B2-Deploy-Play-v0 --export \
    --checkpoint logs/rsl_rl/unitree_b2_deploy_rough/<run>/model_<n>.pt
python tools/sim2sim/evaluate.py --robot b2 --policy logs/rsl_rl/unitree_b2_deploy_rough/<run>/exported/policy.onnx
```

Every run writes `params/deploy.yaml` (`utils/deploy.py`), the file unitree_rl_lab's deployment code
reads on the robot beside `exported/policy.onnx`: gains, default pose, action scale and offset,
observation terms and scales, all in the order of the SDK. tools/sim2sim checks the robot it
simulates against the same file. `play_rsl_rl.py --export` writes one for a run that has none.

#### The gait-clock task

`IL4OP-Velocity-Flat-Unitree-B2-Gait-v0` (`b2_locomotion/gait_env_cfg.py`, experiment
`unitree_b2_gait_flat`) is the task of `logs/B2_deploy/gait_reward`, a run trained in unitree_rl_lab
on another machine: the imported task, with a clock the policy observes and a reward that lifts the
feet in time with it. Its values are the run's (`params/env.yaml`), and so is the code of the clock
and its reward (`b2_locomotion/mdp/gait.py`):

| | imported task | Gait task |
|---|---|---|
| motors | ideal PD, no rotor inertia, joint friction 0.01 | DC motors (torque falling to zero at the rated speed), rotor inertia 0.013 / 0.03 (knee), friction 0.05 |
| policy input | 45 | 47: + `gait_phase`, `[sin, cos]` of a 2 Hz trot clock, from 0 at every episode |
| `footswing` | -- | -15: the swinging feet against a triangular height profile peaking at 14 cm, scaled by the command |
| `base_height` | 0.50 m | 0.55 m (Isaac Lab's `base_height_l2`) |
| `feet_slide` | robot_lab's: a foot's speed against the trunk | Isaac Lab's: a foot's speed over the ground |
| `feet_air_time`, `feet_height` | 0.125, -1.0 | off |
| `dof_vel_l2` | -- | -0.001 |

The clock is called `gait_phase`, where the run called it `clock`: that is the name of the term
unitree_rl_lab's deployment code builds on the robot (`[sin, cos]` of a phase advancing `step_dt /
period` a step, from 0 when the policy takes over), and it reads its `period` (0.5 s) from the
deploy.yaml every run here writes. The run's own deploy.yaml says `clock`, which the robot does not
know: before it goes on a robot, rename that entry `gait_phase` and give it `period: 0.5`. The
configuration sent with the run had `stand_still` at -1.0; the run itself, and this task, at -0.2.

The run's exported policy, in Isaac Lab on this task (Play, no noise), tracks every command from
0.25 m/s to 1 m/s and turning to 1 rad/s within 0.05, and in tools/sim2sim passes every condition
with the smallest errors of any B2 policy here (\|dv\| 0.035 at 0.25 m/s) and its joints at no more
than 66% of their rated speed at 1 m/s (77% with 20 ms of delay). From a stand it still ignores
0.15 m/s and 0.2 rad/s, as the Deploy runs did before their slow commands (see above): a longer run
of this task alone will not change that.

```bash
python isaaclab_experiments/train_rsl_rl.py --task IL4OP-Velocity-Flat-Unitree-B2-Gait-v0 --headless --num_envs 2048 --max_iterations 50000 --seed 42
python isaaclab_experiments/play_rsl_rl.py --task IL4OP-Velocity-Flat-Unitree-B2-Gait-Play-v0 --export \
    --checkpoint logs/rsl_rl/unitree_b2_gait_flat/<run>/model_<n>.pt
python tools/sim2sim/evaluate.py --robot b2 --policy logs/rsl_rl/unitree_b2_gait_flat/<run>/exported/policy.onnx
```

## Adding a task

Put the package in this folder and register its tasks in its own `__init__.py`, then import it
from [`__init__.py`](__init__.py) so that importing `isaaclab_experiments` registers it. Keep a
dependency that is not part of this repository behind a `try/except ImportError`, as the Go2W
and B2 tasks are, so a clone without it still works. A robot config with `joint_sdk_names` (see
`b2_locomotion/robot.py`) makes every run of the task write the `deploy.yaml` the robot needs.

## Afterwards

A trained locomotion policy should be checked in a second simulator before it goes near the
hardware: export it with `play_rsl_rl.py --export` and run it through
[`tools/sim2sim`](../tools/sim2sim/README.md).
