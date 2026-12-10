"""The Unitree B2 as unitree_rl_lab trains it, built from the URDF robot_lab ships.

The imported policy (``logs/rsl_rl/b2_blind_policy``) was trained on ``UNITREE_B2_CFG`` of
unitree_rl_lab: the USD of ``unitree_model/B2`` with ideal PD actuators. That USD is a Git LFS
file of Unitree's Hugging Face repository and is not part of IL4OP, so the robot here is spawned
from the URDF robot_lab carries instead. It is the same robot: the USD is that URDF converted with
its fixed joints merged (the ``*_foot`` joints are marked ``dont_collapse`` and stay), and the
two agree on every mass (74.6 kg in all, 41.4 kg of it the merged trunk), inertia, joint axis and
limit. robot_lab's own B2 differs in what is set on top of the URDF -- DC motors, no
self-collision, 4/0 solver iterations, another standing pose -- so those are taken from
unitree_rl_lab here, as the policy saw them.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, IdealPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

from robot_lab.assets.unitree import UNITREE_B2_CFG as ROBOT_LAB_B2_CFG

from isaaclab_experiments.paths import converted_usd_dir

#: The motors in the order of the SDK (LowCmd / LowState), leg by leg. The policy reads and
#: writes its joints in this order, so the robot needs no reordering between the two.
SDK_JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]


@configclass
class UnitreeArticulationCfg(ArticulationCfg):
    """An articulation that knows the motor order of its robot, as unitree_rl_lab's does.

    ``joint_sdk_names`` is what the deploy.yaml of a run is written in (utils/deploy.py), which is
    what unitree_rl_lab's deployment code and tools/sim2sim read.
    """

    joint_sdk_names: list[str] = None


UNITREE_B2_CFG = UnitreeArticulationCfg(
    spawn=ROBOT_LAB_B2_CFG.spawn.replace(
        # Isaac Lab would convert the URDF into /tmp/IsaacLab, which on a shared node belongs to
        # whoever converted a robot there first (see isaaclab_experiments/paths.py)
        usd_dir=converted_usd_dir("b2"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.58),
        joint_pos={
            ".*R_hip_joint": -0.1,
            ".*L_hip_joint": 0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # the motors of the URDF: 200 N m and 23 rad/s at the hip and the thigh, 320 N m and 14 rad/s
    # at the knee, driven at the gains the robot runs the policy with (deploy.yaml: kp 160, kd 5)
    actuators={
        "M107-24-2": IdealPDActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_thigh_.*"],
            effort_limit=200,
            velocity_limit=23,
            stiffness=160.0,
            damping=5.0,
            friction=0.01,
        ),
        "2": IdealPDActuatorCfg(
            joint_names_expr=[".*_calf_.*"],
            effort_limit=320,
            velocity_limit=14,
            stiffness=160.0,
            damping=5.0,
            friction=0.01,
        ),
    },
    joint_sdk_names=SDK_JOINT_NAMES,
)

#: The B2 of the Gait task's run (``logs/B2_deploy/gait_reward``, unitree_rl_lab's
#: ``UNITREE_B2_DC_CFG`` there): the same robot, with DC motors -- the torque a motor can give
#: falls linearly from its peak at rest to zero at its rated speed -- and the rotor inertia and the
#: joint friction of that run.
UNITREE_B2_DC_CFG = UNITREE_B2_CFG.replace(
    actuators={
        "M107-24-2": DCMotorCfg(
            joint_names_expr=[".*_hip_.*", ".*_thigh_.*"],
            effort_limit=200,
            saturation_effort=200.0,
            velocity_limit=23,
            stiffness=160.0,
            damping=5.0,
            armature=0.013,
            friction=0.05,
        ),
        "2": DCMotorCfg(
            joint_names_expr=[".*_calf_.*"],
            effort_limit=320,
            saturation_effort=320.0,
            velocity_limit=14,
            stiffness=160.0,
            damping=5.0,
            armature=0.03,
            friction=0.05,
        ),
    },
)
