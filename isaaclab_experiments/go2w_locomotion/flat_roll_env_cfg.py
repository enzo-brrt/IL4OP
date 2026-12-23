"""Unitree Go2W flat-terrain locomotion with a commanded base roll.

Extends :class:`~.flat_env_cfg.Go2WFlatEnvCfg` with a roll command.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_go2w.rough_env_cfg import (
    UnitreeGo2WRewardsCfg,
)
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import CommandsCfg

import isaaclab_experiments.go2w_locomotion.mdp as mdp
from isaaclab_experiments.b2_locomotion.mdp.commands import SlowVelocityCommandCfg
from isaaclab_experiments.go1_locomotion.mdp.actions import DelayedJointPositionActionCfg

from .flat_env_cfg import Go2WFlatEnvCfg

WHEEL_JOINT_NAMES = ["FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint"]
WHEEL_BODY_NAMES = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]

#: Longest action delay, in seconds.
ACTION_DELAY = 0.02

#: Leg rotor inertia ranges (kg m^2), +-50 % around the MuJoCo model values.
HIP_THIGH_ARMATURE_RANGE = (0.003, 0.009)
CALF_ARMATURE_RANGE = (0.007, 0.021)


@configclass
class Go2WFlatRollCommandsCfg(CommandsCfg):
    """Velocity command plus a uniformly sampled target base roll."""

    base_roll = mdp.UniformBaseRollCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        debug_vis=True,
        # if max_roll changes, also change it in _roll_scale (mdp/rewards.py)
        ranges=mdp.UniformBaseRollCommandCfg.Ranges(min_roll=-0.4, max_roll=0.4),
    )

    base_height = mdp.UniformBaseHeightCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        debug_vis=True,
        ranges=mdp.UniformBaseHeightCommandCfg.Ranges(min_height=0.4, max_height=0.4),
    )


@configclass
class Go2WFlatRollObservationsCfg:
    """Observation groups with the height and roll commands placed after the velocity command.

    The term order defines the observation vector layout and must not change:
    base_lin_vel, base_ang_vel, projected_gravity, velocity_commands,
    height_command, roll_command, joint_pos, joint_vel, actions.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=2.0)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), clip=(-100.0, 100.0), scale=0.25)
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), clip=(-100.0, 100.0), scale=1.0
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0), scale=1.0
        )
        height_command = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_height"}, clip=(-100.0, 100.0), scale=1.0
        )
        roll_command = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_roll"}, clip=(-100.0, 100.0), scale=1.0
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_without_wheel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True),
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            noise=Unoise(n_min=-1.5, n_max=1.5),
            clip=(-100.0, 100.0),
            scale=0.05,
        )
        actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), scale=1.0)
        # kept so that the robot_lab base configuration can disable it
        height_scan: ObsTerm | None = None

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100.0, 100.0), scale=1.0)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, clip=(-100.0, 100.0), scale=1.0)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100.0, 100.0), scale=1.0)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0), scale=1.0
        )
        height_command = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_height"}, clip=(-100.0, 100.0), scale=1.0
        )
        roll_command = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_roll"}, clip=(-100.0, 100.0), scale=1.0
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_without_wheel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True),
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            },
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), scale=1.0)
        height_scan: ObsTerm | None = None

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2WFlatRollRewardsCfg(UnitreeGo2WRewardsCfg):
    """Go2W rewards plus the terms specific to roll tracking."""

    go2w_joint_mirror_error = RewTerm(
        func=mdp.go2w_joint_mirror_roll,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "hip_reference_weight": 2.0,
            "min_symmetry_scale": 0.75,
            "yaw_max": 1.0,
        },
    )

    wheel_position_penalty = RewTerm(
        func=mdp.wheel_position_penalty_roll,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES)},
    )


@configclass
class Go2WFlatRollEnvCfg(Go2WFlatEnvCfg):
    commands: Go2WFlatRollCommandsCfg = Go2WFlatRollCommandsCfg()
    observations: Go2WFlatRollObservationsCfg = Go2WFlatRollObservationsCfg()
    rewards: Go2WFlatRollRewardsCfg = Go2WFlatRollRewardsCfg()

    def __post_init__(self):
        # post init of parent (rough -> flat -> IL4OP flat)
        super().__post_init__()

        # 2.5 ms physics step, policy still at 50 Hz
        self.sim.dt = 0.0025
        self.decimation = 8
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.sim.enable_scene_query_support = False

        # ------------------------------Commands------------------------------
        # mixed: half heading-controlled yaw rate, half held (joystick-like); 20% get slow walk and/or slow turn
        base = self.commands.base_velocity
        self.commands.base_velocity = SlowVelocityCommandCfg(
            asset_name=base.asset_name,
            resampling_time_range=base.resampling_time_range,
            rel_standing_envs=base.rel_standing_envs,
            rel_heading_envs=0.5,
            heading_command=base.heading_command,
            heading_control_stiffness=base.heading_control_stiffness,
            debug_vis=base.debug_vis,
            ranges=base.ranges,
            rel_slow_envs=0.2,
            slow_lin_vel=(0.1, 0.4),
            slow_ang_vel=(0.1, 0.5),
        )
        self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.rel_standing_envs = 0.1

        # ------------------------------Observations------------------------------
        # the base configuration removes the linear velocity from the policy; restore it
        self.observations.policy.base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=2.0
        )

        # ------------------------------Actions------------------------------
        # delayed actions, same term names and scales as the base task
        self.actions.joint_pos = DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=self.actions.joint_pos.joint_names,
            preserve_order=True,
            scale=self.actions.joint_pos.scale,
            use_default_offset=True,
            clip=self.actions.joint_pos.clip,
            max_delay=round(ACTION_DELAY / self.sim.dt),
        )
        self.actions.joint_vel = mdp.DelayedJointVelocityActionCfg(
            asset_name="robot",
            joint_names=self.actions.joint_vel.joint_names,
            preserve_order=True,
            scale=self.actions.joint_vel.scale,
            use_default_offset=True,
            clip=self.actions.joint_vel.clip,
        )

        # ------------------------------Events------------------------------
        # rotor inertia, which the MuJoCo model has and the URDF does not
        self.events.randomize_hip_thigh_armature = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|thigh)_joint"),
                "armature_distribution_params": HIP_THIGH_ARMATURE_RANGE,
                "operation": "abs",
                "distribution": "uniform",
            },
        )
        self.events.randomize_calf_armature = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_calf_joint"),
                "armature_distribution_params": CALF_ARMATURE_RANGE,
                "operation": "abs",
                "distribution": "uniform",
            },
        )
        # no external force or torque on the base
        self.events.randomize_apply_external_force_torque = None
        # sliding friction up to 1.0
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.3, 1.0)

        # ------------------------------Rewards------------------------------
        # sharper velocity tracking 
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.35
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.35

        # track the commanded base height, measured from the terrain under the base
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_penalty,
            weight=-40.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=self.base_link_name),
                "sensor_cfg": SceneEntityCfg("height_scanner_base"),
                "target_height": None,
                "command_name": "base_height",
            },
        )

        # track the commanded base roll
        self.rewards.roll_l2 = RewTerm(
            func=mdp.track_base_roll_penalty,
            weight=-10.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=self.base_link_name),
                "target_roll": None,
                "command_name": "base_roll",
            },
        )
        self.rewards.roll_exp = RewTerm(
            func=mdp.track_base_roll_exp,
            weight=3.0,
            params={"command_name": "base_roll", "std": 0.1},
        )

        # keep the wheels at a nominal stance width and length
        self.rewards.feet_distance_l2 = RewTerm(
            func=mdp.feet_distance_xy_penalty,
            weight=-2.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
                "stance_width": 0.30,
                "stance_length": 0.40,
                "tolerance_x": 0.08,
                "tolerance_y": 0.04,
            },
        )

        # stand_still reduced when a base roll is commanded
        self.rewards.stand_still_roll = RewTerm(
            func=mdp.stand_still_roll,
            weight=self.rewards.stand_still.weight,
            params={
                "command_name": "base_velocity",
                "command_threshold": self.rewards.stand_still.params["command_threshold"],
                "asset_cfg": SceneEntityCfg("robot", joint_names=self.leg_joint_names),
                "roll_fade_range": 0.05,
                "min_roll_scale": 0.1,
            },
        )

        # replaced by stand_still_roll
        self.rewards.stand_still.weight = 0

        # upward measured from the commanded base roll
        self.rewards.upward_roll = RewTerm(
            func=mdp.upward_roll,
            weight=self.rewards.upward.weight,
            params={"command_name": "base_roll"},
        )
        # replaced by upward_roll
        self.rewards.upward.weight = 0

        # keep the wheels still when no velocity is commanded
        self.rewards.wheel_action_still = RewTerm(
            func=mdp.wheel_action_still_penalty,
            weight=-0.1,
            params={
                "command_name": "base_velocity",
                "command_threshold": self.rewards.stand_still_roll.params["command_threshold"],
            },
        )

        # the energy of the wheels costs as much as the energy of the legs
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.joint_torques_wheel_l2.weight = self.rewards.joint_torques_l2.weight

        # keep the leg torques under 90 % of the motor limit
        self.rewards.joint_torque_limit = RewTerm(
            func=mdp.joint_torque_limit_penalty,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=self.leg_joint_names), "soft_ratio": 0.9},
        )

        # keep the legs and wheels quiet when no velocity is commanded (W)
        self.rewards.joint_power_still = RewTerm(
            func=mdp.joint_power_still_penalty,
            weight=-0.02,
            params={
                "command_name": "base_velocity",
                "command_threshold": self.rewards.stand_still_roll.params["command_threshold"],
                "asset_cfg": SceneEntityCfg("robot", joint_names=self.joint_names),
            },
        )

        self.rewards.joint_pos_penalty.weight = -0.05
        self.rewards.joint_acc_wheel_l2.weight = 0
        self.rewards.joint_mirror.weight = -0.2
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["FL_(hip|thigh|calf)_joint", "RL_(hip|thigh|calf)_joint"],
            ["FR_(hip|thigh|calf)_joint", "RR_(hip|thigh|calf)_joint"],
        ]

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "Go2WFlatRollEnvCfg":
            self.disable_zero_weight_rewards()
