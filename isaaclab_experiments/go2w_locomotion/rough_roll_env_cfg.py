"""Unitree Go2W rough-terrain locomotion with a commanded base roll.

Extends :class:`~.rough_env_cfg.Go2WRoughEnvCfg` with the roll task of
:class:`~.flat_roll_env_cfg.Go2WFlatRollEnvCfg`: the policy must track a base
roll command while following velocity commands on rough terrain.
"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_experiments.go2w_locomotion.mdp as mdp

from .flat_roll_env_cfg import (
    Go2WFlatRollCommandsCfg,
    Go2WFlatRollObservationsCfg,
    Go2WFlatRollRewardsCfg,
)
from .rough_env_cfg import Go2WRoughEnvCfg


@configclass
class Go2WRoughRollEnvCfg(Go2WRoughEnvCfg):
    commands: Go2WFlatRollCommandsCfg = Go2WFlatRollCommandsCfg()
    observations: Go2WFlatRollObservationsCfg = Go2WFlatRollObservationsCfg()
    rewards: Go2WFlatRollRewardsCfg = Go2WFlatRollRewardsCfg()

    def __post_init__(self):
        # post init of parent (robot_lab rough -> IL4OP rough)
        super().__post_init__()

        self.sim.enable_scene_query_support = False

        # ------------------------------Commands------------------------------
        self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.rel_standing_envs = 0.1

        # ------------------------------Observations------------------------------
        # the base configuration removes the linear velocity from the policy; restore it
        self.observations.policy.base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=2.0
        )

        # ------------------------------Rewards------------------------------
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

        self.rewards.joint_pos_penalty.weight = -0.05
        self.rewards.joint_acc_wheel_l2.weight = 0
        self.rewards.joint_mirror.weight = -0.2
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["FL_(hip|thigh|calf)_joint", "RL_(hip|thigh|calf)_joint"],
            ["FR_(hip|thigh|calf)_joint", "RR_(hip|thigh|calf)_joint"],
        ]

        # ------------------------------Differences with the flat task------------------------------
        # the critic sees the terrain but the policy stays blind
        self.observations.critic.height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
            scale=1.0,
        )

        # the wheels must push to stand still on a slope
        self.rewards.wheel_action_still.weight = 0

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "Go2WRoughRollEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class Go2WRoughRollEnvCfg_PLAY(Go2WRoughRollEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

         # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # every tile at the same difficulty
        terrain_generator = self.scene.terrain.terrain_generator
        terrain_generator.num_rows = 5
        terrain_generator.num_cols = 10
        terrain_generator.difficulty_range = (1.0, 1.0)
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_push_robot = None
        
        # If the weight of rewards is 0, set rewards to None
        self.disable_zero_weight_rewards()
