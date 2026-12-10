"""The B2 velocity task with a gait clock: the task of the run ``logs/B2_deploy/gait_reward``.

That run was trained in a unitree_rl_lab on another machine (``RobotBlindEnvCfg`` of its
``params/velocity_env_cfg.py``, recorded in its ``params/env.yaml``). It is the imported policy's
task (``velocity_env_cfg.py``) with a clock the policy observes and a reward that lifts the feet in
time with it. Every value below is the run's; what changed is where things come from -- the robot
from robot_lab's URDF, the clock and its reward from ``mdp/gait.py`` -- and the name of the clock,
``gait_phase``, which is what the deployment code calls it (see ``mdp/gait.py``).

What it differs from the imported policy's task by:

=========================  ===========================================  ==============================
                           imported task                                Gait task (the run's)
=========================  ===========================================  ==============================
motors                     ideal PD, no rotor inertia, friction 0.01    DC motors, armature 0.013 (hip,
                                                                        thigh) / 0.03 (knee), friction
                                                                        0.05
observation (policy)       45                                           47: + gait_phase, a 2 Hz trot
                                                                        clock [sin, cos]
base_height                0.50 m, robot_lab's (faded out as it tips)   0.55 m, Isaac Lab's base_height_l2
feet_slide                 robot_lab's: foot speed against the trunk    Isaac Lab's: foot speed over the
                                                                        ground (slip)
feet_air_time, feet_height 0.125, -1.0                                  off
footswing                  --                                           -15: swing height against the
                                                                        clock (FootClearanceReward)
joint speed (dof_vel_l2)   --                                           -0.001
=========================  ===========================================  ==============================

On the robot the clock is ``gait_phase`` of unitree_rl_lab's deployment, with ``period`` 0.5 from
deploy.yaml; it starts from 0 when the policy takes over, as it does here at every episode.
"""

from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_experiments.b2_locomotion.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import feet_slide as feet_slide_world
from isaaclab_experiments.b2_locomotion.robot import UNITREE_B2_DC_CFG
from isaaclab_experiments.b2_locomotion.velocity_env_cfg import PlayMixin, UnitreeB2FlatEnvCfg

#: the feet in the order of the clock's legs, [FL, FR, RL, RR]
FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]

#: the trot of the run: one cycle every 0.5 s (2 Hz), the diagonals half a cycle apart
GAIT_CLOCK = ObsTerm(func=mdp.GaitClock, params={"period": 0.5, "gait": (0.5, 0.0, 0.0), "kappa": 0.07})


@configclass
class UnitreeB2GaitFlatEnvCfg(UnitreeB2FlatEnvCfg):
    """Blind walking on a flat floor, in time with a gait clock (see the module docstring)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = UNITREE_B2_DC_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # -- the clock, last in both groups, as in the run (a policy of 47 inputs, a critic of 50)
        self.observations.policy.gait_phase = GAIT_CLOCK.replace()
        self.observations.critic.gait_phase = GAIT_CLOCK.replace()

        # -- rewards: the run's
        self.rewards.dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
        self.rewards.feet_air_time = None
        self.rewards.feet_height = None
        self.rewards.base_height = RewTerm(
            func=mdp.base_height_l2, weight=-5.0, params={"target_height": 0.55, "asset_cfg": SceneEntityCfg("robot")}
        )
        self.rewards.feet_slide = RewTerm(
            func=feet_slide_world,
            weight=-0.2,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            },
        )
        self.rewards.footswing = RewTerm(
            func=mdp.FootClearanceReward,
            weight=-15.0,
            params={
                "target_height": 0.14,
                "desired_base_height": 0.55,
                "foot_radius": 0.032,
                "clock_term_name": "gait_phase",
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET, preserve_order=True),
            },
        )
        # the run's weight; the configuration sent with it had raised it to -1.0
        self.rewards.stand_still.weight = -0.2


@configclass
class UnitreeB2GaitFlatEnvCfg_PLAY(PlayMixin, UnitreeB2GaitFlatEnvCfg):
    pass
