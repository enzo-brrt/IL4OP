"""The B2 velocity task, trained for the real robot.

The imported policy's task (``velocity_env_cfg.py``) is kept as it was, as the baseline. This one
starts from it and changes what the sim-to-sim study (tools/sim2sim/README.md) and the deployment
code say the robot differs by. What the robot runs is untouched -- the 45 observations and their
scales, the action and its scale, the default pose, kp 160 / kd 5, 50 Hz -- so a policy trained here
is deployed with unitree_rl_lab's code and checked by tools/sim2sim exactly as the imported one is.

What changes, and why:

=============================  ==============================================  ======================
                               imported task                                   here
=============================  ==============================================  ======================
rotor inertia (armature)       none                                            0.05 - 0.15 kg m^2
action latency                 none                                            0 - 20 ms
trunk mass                     +0 - 3 kg                                       -5 - +10 kg
centre of mass (z)             +-1 cm                                          +-3 cm
ground friction (static)       0.8 - 1.0                                       0.4 - 1.2
joint friction                 0.01                                            0 - 0.02
pushes                         +-0.5 m/s every 10 - 15 s                       +-0.6 m/s every 8 - 12 s
ends an episode                a joint past 90% of its range                   that, a tilt past 1 rad, a trunk on the ground
standing commands              2% of the robots                                10%
slow commands                  under 1% of the draws below 0.25                20% of the draws
knee speed (14 rad/s rated)    -0.1 above 90%                                  -1.0 above 90%
feet_slide                     foot speed relative to the trunk                the foot's slip on the ground
velocity tracking (std)        0.5 m/s, 0.5 rad/s                              0.35, 0.35
ground                         flat                                            flat, or blind rough + slopes (curriculum)
ride and foot heights          above z = 0                                     above the feet on the ground
policy network                 bare                                            observation normalization (exported in)
=============================  ==============================================  ======================

- **Rotor inertia** is the largest sim-to-sim gap found: MuJoCo with Unitree's 0.1 kg m^2 makes the
  imported policy step 35% slower and lift its feet 70% higher than it does in training. The real
  B2 has a rotor; its value is not published, so it is drawn around Unitree's.
- **Latency**: the deployment runs the policy in a thread of its own and writes the targets from
  another, so a target always reaches the motors some milliseconds late; the imported policy, never
  trained with any, takes its knee past its rated speed at 20 ms.
- **Termination at 1 rad of tilt** is what the deployment does (``bad_orientation(env, 1.0)`` drops
  to Passive), so training stops there too, and the policy is punished for getting there.
- **Mass**: the URDF says 74.6 kg; a B2 with its battery and whatever it carries may be lighter or
  heavier than that, so the range covers both.
- **Slow commands**: on the robot the joystick is the command, so every start and stop passes
  through the slow ones. The first run of this task (``logs/B2_deploy``) would not walk below
  0.25 m/s, nor turn below 0.3 rad/s: it stood, or stepped in place with its feet sliding, in Isaac
  Lab as in MuJoCo. The rewards hardly asked it to. ``feet_slide`` -- robot_lab's term, which the
  port of the imported task had to stand in for unitree_rl_lab's -- measures a foot against the
  trunk, so a planted foot is charged the walking speed: walking at 0.25 m/s cost 0.14 a second of
  it, while standing still cost 0.22 a second of tracking at a std of 0.5 (Deploy rewards, Isaac
  Lab). Here the feet are charged for slipping, which is what the term is meant for, and the
  tracking is sharper, so that standing still at 0.25 m/s costs 0.40 a second instead. The second
  run, trained so, walks at 0.25 m/s but still stands at 0.2 m/s and at 0.2 rad/s, although walking
  there now pays: Isaac Lab draws each axis uniformly over +-1, so a command under 0.25 came less
  than once in a hundred draws, and the policy never practised one. 20% of the robots now get a slow
  walk, a slow turn or both (``mdp.SlowVelocityCommand``).
"""

from __future__ import annotations

import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import isaaclab_experiments.b2_locomotion.mdp as mdp
from isaaclab_experiments.paths import TERRAIN_CACHE_DIR
from isaaclab_experiments.b2_locomotion.robot import SDK_JOINT_NAMES
from isaaclab_experiments.b2_locomotion.velocity_env_cfg import CurriculumCfg, UnitreeB2FlatEnvCfg
from isaaclab_experiments.go1_locomotion.mdp.actions import DelayedJointPositionActionCfg

FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]

#: Ride height of the trunk above the centres of the feet on the ground, in metres. The imported
#: task asks for 0.50 m above the floor, which with feet of 32 mm radius is 0.468 above their centres.
RIDE_HEIGHT = 0.47

#: Longest delay of an action, in physics steps of 5 ms: 0 - 20 ms, drawn per robot at every reset.
ACTION_DELAY_STEPS = 4

#: Rotor inertia drawn for every joint, kg m^2, around the 0.1 of Unitree's MuJoCo model of the B2.
ARMATURE_RANGE = (0.05, 0.15)

#: What a blind robot meets outside a lab: flat floor, uneven ground of 1 - 6 cm, and ramps up to
#: 14 degrees. No stairs or boxes, which a robot that cannot see them should not be asked to climb.
DEPLOY_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=True,
    cache_dir=TERRAIN_CACHE_DIR,   # not the shared /tmp/isaaclab/terrains
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.4, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.2, slope_range=(0.0, 0.25), platform_width=2.0, border_width=0.25
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.2, slope_range=(0.0, 0.25), platform_width=2.0, border_width=0.25
        ),
    },
)


@configclass
class UnitreeB2DeployFlatEnvCfg(UnitreeB2FlatEnvCfg):
    """The imported task, with what the real robot differs by (see the module docstring)."""

    def __post_init__(self):
        super().__post_init__()
        feet_asset = SceneEntityCfg("robot", body_names=FEET, preserve_order=True)
        feet_sensor = SceneEntityCfg("contact_forces", body_names=FEET, preserve_order=True)

        # -- the action reaches the motors late, as on the robot: same term name, scale and offset,
        # so deploy.yaml and the deployment code do not see a difference
        self.actions.JointPositionAction = DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=SDK_JOINT_NAMES,
            preserve_order=True,
            scale={".*_hip_joint": 0.125, "^(?!.*_hip_joint).*": 0.25},
            use_default_offset=True,
            clip={".*": (-100.0, 100.0)},
            max_delay=ACTION_DELAY_STEPS,
        )

        # -- commands: a robot that is told to stand has to stand still, on the robot more than anywhere,
        # and one given a slow command has to follow it (see the module docstring)
        base = self.commands.base_velocity
        self.commands.base_velocity = mdp.SlowVelocityCommandCfg(
            asset_name=base.asset_name,
            resampling_time_range=base.resampling_time_range,
            rel_standing_envs=0.1,
            rel_heading_envs=base.rel_heading_envs,
            heading_command=base.heading_command,
            heading_control_stiffness=base.heading_control_stiffness,
            debug_vis=base.debug_vis,
            ranges=base.ranges,
            rel_slow_envs=0.2,
            slow_lin_vel=(0.1, 0.4),
            slow_ang_vel=(0.1, 0.5),
        )

        # -- randomization
        self.events.physics_material.params["static_friction_range"] = (0.4, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.3, 1.0)
        self.events.add_base_mass.params["mass_distribution_params"] = (-5.0, 10.0)
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.03, 0.03)
        }
        self.events.joint_armature = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "armature_distribution_params": ARMATURE_RANGE,
                "operation": "abs",
                "distribution": "uniform",
            },
        )
        self.events.joint_friction = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "friction_distribution_params": (0.0, 0.02),
                "operation": "abs",
                "distribution": "uniform",
            },
        )
        self.events.push_robot.interval_range_s = (8.0, 12.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-0.6, 0.6), "y": (-0.6, 0.6)}

        # -- rewards
        # heights from the feet on the ground, so that they hold on a slope as on the floor
        self.rewards.base_height = RewTerm(
            func=mdp.base_height_above_feet,
            weight=-5.0,
            params={"target_height": RIDE_HEIGHT, "asset_cfg": feet_asset, "sensor_cfg": feet_sensor},
        )
        self.rewards.feet_height = RewTerm(
            func=mdp.feet_clearance_above_stance,
            weight=-1.0,
            params={
                "command_name": "base_velocity",
                "asset_cfg": feet_asset,
                "sensor_cfg": feet_sensor,
                "target_height": 0.12,
                "tanh_mult": 4.0,
            },
        )
        # keep the knee well under the 14 rad/s it is rated for: past it the real motor has no torque
        self.rewards.dof_vel_limits.weight = -1.0
        # charge the feet for slipping, not the robot for walking (see the module docstring), and make
        # a slow command worth following, which the joystick gives at every start and stop
        self.rewards.feet_slide = None
        self.rewards.feet_slip = RewTerm(
            func=mdp.feet_slip, weight=-0.2, params={"asset_cfg": feet_asset, "sensor_cfg": feet_sensor}
        )
        self.rewards.track_lin_vel_xy.params["std"] = 0.35
        self.rewards.track_ang_vel_z.params["std"] = 0.35

        # -- terminations: where the deployment gives up, and a trunk on the ground
        self.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
        self.terminations.base_contact = DoneTerm(
            func=mdp.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 1.0},
        )


@configclass
class UnitreeB2DeployRoughEnvCfg(UnitreeB2DeployFlatEnvCfg):
    """The same on the deploy terrain, moving up it as the robot walks the length of its patch."""

    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = DEPLOY_TERRAIN_CFG.replace()   # a copy: play edits it
        super().__post_init__()


class DeployPlayMixin:
    """One robot as tools/sim2sim builds it, to compare the two by eye.

    No randomization, noise, pushes or latency; the rotor inertia of the MuJoCo model (0.1 kg m^2), a
    ground friction of 1, and the standing robots and the heading control of the training kept.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
            self.scene.terrain.max_init_terrain_level = None
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.add_base_mass = None
        self.events.randomize_com_positions = None
        self.events.randomize_actuator_gains = None
        self.events.joint_friction = None
        self.events.joint_armature.params["armature_distribution_params"] = (0.1, 0.1)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.actions.JointPositionAction.max_delay = 0
        self.terminations.joint_pos_out_of_limit = None


@configclass
class UnitreeB2DeployFlatEnvCfg_PLAY(DeployPlayMixin, UnitreeB2DeployFlatEnvCfg):
    pass


@configclass
class UnitreeB2DeployRoughEnvCfg_PLAY(DeployPlayMixin, UnitreeB2DeployRoughEnvCfg):
    pass
