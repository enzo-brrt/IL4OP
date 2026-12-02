"""The Unitree B2 velocity task the imported blind policy was trained on.

Ported from the run's own ``params/velocity_env_cfg.py`` (``logs/rsl_rl/b2_blind_policy``), a
unitree_rl_lab task, with the configuration that trained it: ``RobotBlindEnvCfg``, recorded in
the run's ``params/env.yaml``. Every value below is the run's. What changed is only where things
come from -- the robot from robot_lab's URDF (see ``robot.py``), the MDP terms from this package
(see ``mdp/``) -- and what the blind task carried without using: the height scanner, which nothing
read once its observation was removed, is not in the scene.

The policy sees what the robot measures and nothing else: 45 numbers, the joints in the order of
the SDK. That is also what unitree_rl_lab's deployment builds on the robot, and what
tools/sim2sim builds in MuJoCo.

=========================  ==========================================================
observation (policy, 45)   base_ang_vel x0.25, projected_gravity, velocity_commands,
                           joint_pos_rel, joint_vel_rel x0.05, last_action
observation (critic, 48)   the same unscaled and noiseless, plus base_lin_vel
action (12)                joint position targets: default + 0.125 (hips) / 0.25 x action
control                    50 Hz policy (dt 5 ms x decimation 4), ideal PD kp 160 kd 5
=========================  ==========================================================
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_experiments.b2_locomotion.mdp as mdp
from isaaclab_experiments.paths import TERRAIN_CACHE_DIR
from isaaclab_experiments.b2_locomotion.robot import SDK_JOINT_NAMES, UNITREE_B2_CFG

#: the joints in the order the policy reads and writes them
SDK_JOINTS = SceneEntityCfg("robot", joint_names=SDK_JOINT_NAMES, preserve_order=True)

#: The rough ground of the run's configuration for a blind robot (``BLIND_ROUGH_TERRAIN_CFG``):
#: flat patches and random roughness of 1 - 6 cm, harder as the curriculum moves the robot up.
#: Stairs, boxes and slopes stay out, as a robot that cannot see them cannot be asked to climb them.
BLIND_ROUGH_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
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
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """A flat floor, the robot, and the contact sensor the rewards read."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = UNITREE_B2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Randomization: friction, payload and its centre of mass, motor gains, pushes."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.0),
            "dynamic_friction_range": (0.1, 0.8),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 32,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.0, 3.0),
            "operation": "add",
        },
    )
    randomize_com_positions = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.5, 1.5), "velocity_range": (-0.0, 0.0)},
    )
    # the gains of every motor, 0.8 - 1.5 times kp 160 and kd 5, drawn again at every reset
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.5),
            "damping_distribution_params": (0.8, 1.5),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class CommandsCfg:
    """A velocity of up to 1 m/s and 1 rad/s; half of the robots steer to a heading instead."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=0.5,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
    )


@configclass
class ActionsCfg:
    """Joint position targets around the default pose, in the order of the SDK."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=SDK_JOINT_NAMES,
        preserve_order=True,
        scale={".*_hip_joint": 0.125, "^(?!.*_hip_joint).*": 0.25},
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """What the robot measures: its IMU, its encoders, the command and its own last action."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), clip=(-100.0, 100.0), scale=0.25)
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), clip=(-100.0, 100.0), scale=1.0
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0), scale=1.0
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SDK_JOINTS},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SDK_JOINTS},
            noise=Unoise(n_min=-1.5, n_max=1.5),
            clip=(-100.0, 100.0),
            scale=0.05,
        )
        last_action = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), scale=1.0)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """The same without noise or scaling, and the base velocity the robot cannot measure."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100.0, 100.0), scale=1.0)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, clip=(-100.0, 100.0), scale=1.0)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100.0, 100.0), scale=1.0)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0), scale=1.0
        )
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SDK_JOINTS}, clip=(-100.0, 100.0), scale=1.0)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SDK_JOINTS}, clip=(-100.0, 100.0), scale=1.0)
        last_action = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), scale=1.0)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # -- penalties
    is_terminated = RewTerm(func=mdp.is_terminated, weight=-20.0)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.125,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="^(?!.*.*_foot).*"), "threshold": 1.0},
    )
    base_height = RewTerm(
        func=mdp.base_height, weight=-5.0, params={"target_height": 0.50, "asset_cfg": SceneEntityCfg("robot")}
    )
    # -- actuator limits
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    dof_vel_limits = RewTerm(func=mdp.joint_vel_limits, weight=-0.1, params={"soft_ratio": 0.9})
    dof_torque_limits = RewTerm(func=mdp.applied_torque_limits, weight=-0.01)
    # -- gait
    joint_mirror = RewTerm(
        func=mdp.joint_mirror,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mirror_joints": [["FR_(thigh|calf).*", "RL_(thigh|calf).*"], ["FL_(thigh|calf).*", "RR_(thigh|calf).*"]],
        },
    )
    hip_joint_position = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")}
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    feet_height = RewTerm(
        func=mdp.feet_height,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "target_height": 0.12,
            "tanh_mult": 4.0,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    stand_still = RewTerm(
        func=mdp.stand_still, weight=-0.2, params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")}
    )


@configclass
class TerminationsCfg:
    """The episode runs out, or a joint leaves 90% of its range. A fall alone does not end it."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    joint_pos_out_of_limit = DoneTerm(
        func=mdp.joint_pos_out_of_limit,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["FL_.*", "FR_.*", "RL_.*", "RR_.*"])},
    )


@configclass
class CurriculumCfg:
    """The rough task moves a robot up the terrain once it walks the length of its patch."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class UnitreeB2FlatEnvCfg(ManagerBasedRLEnvCfg):
    """Blind walking on a flat floor: the task of the imported policy."""

    scene: RobotSceneCfg = RobotSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg | None = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # the contact sensor is read by the rewards at every physics step
        self.scene.contact_forces.update_period = self.sim.dt
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = getattr(self.curriculum, "terrain_levels", None) is not None


@configclass
class UnitreeB2RoughEnvCfg(UnitreeB2FlatEnvCfg):
    """The same blind policy on rough ground, with the terrain curriculum.

    Same observation and action as the flat task, so its policies run in tools/sim2sim and on the
    robot exactly as the flat ones do.
    """

    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = BLIND_ROUGH_TERRAIN_CFG.replace()   # a copy: play edits it
        super().__post_init__()


class PlayMixin:
    """What a task shown to a person differs by: fewer robots, and no joint-limit termination."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 2
            self.scene.terrain.terrain_generator.num_cols = 5
        self.terminations.joint_pos_out_of_limit = None


@configclass
class UnitreeB2FlatEnvCfg_PLAY(PlayMixin, UnitreeB2FlatEnvCfg):
    pass


@configclass
class UnitreeB2RoughEnvCfg_PLAY(PlayMixin, UnitreeB2RoughEnvCfg):
    pass
