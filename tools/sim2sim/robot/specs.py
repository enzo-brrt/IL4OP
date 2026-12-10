"""The robots this harness knows, and what it takes to drive each of them.

Everything here is read off the robot or its deployment configuration: the joint order
Isaac Lab uses, the poses and gains of the built-in controller, and the observation each
trained policy expects.

A policy is trained over a wide range of commands, ``command_limits``, and the top of that
range is a lot of speed to hand someone at a keyboard: ``drive_limits`` is what driving it
asks for instead, near what the gait of the controller does, so that the robot behaves much
the same whoever has the legs. ``--speed`` opens it up again, never past what was trained.
"""

from __future__ import annotations

from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"

GO1_JOINTS = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]
GO1_DEFAULT = {  # UNITREE_GO1_CFG.init_state.joint_pos
    "FL_hip_joint": 0.1, "FR_hip_joint": -0.1, "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
    "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
    "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
}

# Go2W keeps the leg joints first and the four wheels last, in the order robot_lab uses
GO2W_JOINTS = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
]
#: The pose the Go1 policies are trained around, which is also their action offset and the
#: zero of ``joint_pos`` in their observation: the thigh and calf angles the built-in
#: controller stands at, with the abduction of the Isaac Lab default for a wider stance.
#: It is ``STAND_POSE`` in isaaclab_experiments/go1_locomotion*/rough_env_cfg.py, and a
#: policy has to be run with the pose it was trained with -- ``--nominal legacy`` is the
#: Isaac Lab default that the policies trained before that change used.
GO1_STAND = {j: (0.1 if j.startswith(("FL", "RL")) else -0.1) if "hip" in j
             else 0.67 if "thigh" in j else -1.3 for j in GO1_JOINTS}

GO2W_WHEELS = GO2W_JOINTS[12:]
GO2W_DEFAULT = {j: (0.0 if "hip" in j or "foot" in j else 0.8 if "thigh" in j else -1.5) for j in GO2W_JOINTS}

#: The B2 policies of unitree_rl_lab read and write their joints in the order of the SDK, leg
#: by leg (FR, FL, RR, RL), which is also the order of the motors in LowCmd: the deploy.yaml
#: of such a policy has joint_ids_map = 0..11, so nothing is reordered between the two.
B2_JOINTS = GO2W_JOINTS[:12]
#: default_joint_pos of the deploy.yaml, which is the action offset and the zero of joint_pos_rel
B2_DEFAULT = {j: (-0.1 if j.startswith(("FR", "RR")) else 0.1) if "hip" in j
              else (0.8 if j.startswith("F") else 1.0) if "thigh" in j else -1.5 for j in B2_JOINTS}

ROBOTS = {
    "go1": {
        "scene": MODELS / "go1_scene.xml",
        "joints": GO1_JOINTS,
        "default": GO1_STAND,
        "legacy_default": GO1_DEFAULT,   # the Isaac Lab pose, for policies trained on it
        "action_scale": 0.25,          # actions.joint_pos.scale
        "base_body": "trunk",
        # Isaac Lab drives the Go1 through a learned actuator network; MuJoCo gets the PD
        # gains Unitree publishes for the same joints, which is part of the sim-to-sim gap
        "kp": 20.0,
        "kd": 0.5,
        "decimation": 20,              # 0.001 s * 20 = 50 Hz policy, 1 kHz control
        "fall_height": 0.18,
        "spawn_height": 0.42,
        "wheels": [],
        # 45 inputs: what the robot can measure, which is what the policies are trained on
        # now; the base linear velocity it cannot measure is left to the critic
        "obs": [("base_ang_vel", 1.0), ("projected_gravity", 1.0), ("velocity_commands", 1.0),
                ("joint_pos", 1.0), ("joint_vel", 1.0), ("actions", 1.0)],
        # 49 inputs: the contact-framework policy also sees the ContactNet estimate
        "obs_49": [("base_ang_vel", 1.0), ("projected_gravity", 1.0), ("velocity_commands", 1.0),
                   ("joint_pos", 1.0), ("joint_vel", 1.0), ("contact_probabilities", 1.0),
                   ("actions", 1.0)],
        # 48 and 52 inputs: the same, for the policies trained while the base linear
        # velocity was still in the observation
        "obs_48": [("base_lin_vel", 1.0), ("base_ang_vel", 1.0), ("projected_gravity", 1.0),
                   ("velocity_commands", 1.0), ("joint_pos", 1.0), ("joint_vel", 1.0),
                   ("actions", 1.0)],
        "obs_52": [("base_lin_vel", 1.0), ("base_ang_vel", 1.0), ("projected_gravity", 1.0),
                   ("velocity_commands", 1.0), ("joint_pos", 1.0), ("joint_vel", 1.0),
                   ("contact_probabilities", 1.0), ("actions", 1.0)],
        "command_limits": (1.0, 1.0, 1.0),      # the ranges the policy was trained on
        "drive_limits": (0.6, 0.3, 0.8),        # and what driving it by hand asks for
        "height_limits": None,
        "roll_limits": None,
        # the folded pose and the stand-up routine of the Unitree controller, taken from
        # unitree_rl_lab/deploy/robots/go2/config/config.yaml (FixStand: qs, kp, kd, ts)
        "folded": {j: (0.0 if "hip" in j else 1.36 if "thigh" in j else -2.65) for j in GO1_JOINTS},
        # stand(): a 2 s ramp to [0, 0.67, -1.3] with Kp 70/180/300 and Kd 3/8/15
        "fix_stand": {j: (0.0 if "hip" in j else 0.67 if "thigh" in j else -1.3) for j in GO1_JOINTS},
        "stand_kp": {j: (70.0 if "hip" in j else 180.0 if "thigh" in j else 300.0) for j in GO1_JOINTS},
        "stand_kd": {j: (3.0 if "hip" in j else 8.0 if "thigh" in j else 15.0) for j in GO1_JOINTS},
        "damping_kd": {j: 3.0 for j in GO1_JOINTS},
        # paramInit() holds the measured position with the same gains
        "rest_kp": {j: (70.0 if "hip" in j else 180.0 if "thigh" in j else 300.0) for j in GO1_JOINTS},
        "rest_kd": {j: (3.0 if "hip" in j else 8.0 if "thigh" in j else 15.0) for j in GO1_JOINTS},
        "lying_height": 0.09,
        "stand_waypoints": [("fix_stand", 2.0)],   # moveAllPosition(pos, 2*1000)
    },
    "go2w": {
        "scene": MODELS / "go2w_scene.xml",
        "joints": GO2W_JOINTS,
        "default": GO2W_DEFAULT,
        # hips move half as much as the other leg joints; the wheels are velocity targets
        "action_scale": {**{j: 0.125 if "hip" in j else 0.25 for j in GO2W_JOINTS[:12]},
                         **{j: 5.0 for j in GO2W_WHEELS}},
        "base_body": "base",
        "kp": {**{j: 25.0 for j in GO2W_JOINTS[:12]}, **{j: 0.0 for j in GO2W_WHEELS}},
        "kd": 0.5,
        "decimation": 20,
        "fall_height": 0.20,
        "spawn_height": 0.45,
        "wheels": GO2W_WHEELS,
        # 61 inputs: the flat-z policy also sees its base-height command
        "obs": [("base_lin_vel", 2.0), ("base_ang_vel", 0.25), ("projected_gravity", 1.0),
                ("velocity_commands", 1.0), ("height_command", 1.0), ("joint_pos", 1.0),
                ("joint_vel", 0.05), ("actions", 1.0)],
        # 62 inputs: the flat-roll policy also sees its base-roll command
        "obs_62": [("base_lin_vel", 2.0), ("base_ang_vel", 0.25), ("projected_gravity", 1.0),
                   ("velocity_commands", 1.0), ("height_command", 1.0), ("roll_command", 1.0),
                   ("joint_pos", 1.0), ("joint_vel", 0.05), ("actions", 1.0)],
        # 60 inputs: the rough policy sees the base velocity but has no height command
        "obs_60": [("base_lin_vel", 2.0), ("base_ang_vel", 0.25), ("projected_gravity", 1.0),
                   ("velocity_commands", 1.0), ("joint_pos", 1.0), ("joint_vel", 0.05), ("actions", 1.0)],
        # 57 inputs: the stock flat policy sees neither base velocity nor height
        "obs_57": [("base_ang_vel", 0.25), ("projected_gravity", 1.0), ("velocity_commands", 1.0),
                   ("joint_pos", 1.0), ("joint_vel", 0.05), ("actions", 1.0)],
        "command_limits": (1.5, 1.0, 1.0),
        "drive_limits": (1.0, 0.4, 0.8),
        "height_limits": (0.25, 0.40),
        "roll_limits": (-0.40, 0.40),
        # same routine, from unitree_rl_lab/deploy/robots/go2w/config/config.yaml
        "folded": {j: (0.0 if "hip" in j or "foot" in j else 1.36 if "thigh" in j else -2.65)
                   for j in GO2W_JOINTS},
        "fix_stand": {j: (0.0 if "hip" in j or "foot" in j else 0.8 if "thigh" in j else -1.5)
                      for j in GO2W_JOINTS},
        # the wheels are never position controlled: the controller only brakes them
        "stand_kp": {j: (0.0 if "foot" in j else 60.0 if "hip" in j else 80.0) for j in GO2W_JOINTS},
        "stand_kd": {j: (3.0 if "foot" in j else 5.0 if "hip" in j else 4.0) for j in GO2W_JOINTS},
        "damping_kd": {j: 3.0 for j in GO2W_JOINTS},
        "rest_kp": {j: (0.0 if "foot" in j else 60.0 if "hip" in j else 80.0) for j in GO2W_JOINTS},
        "rest_kd": {j: (3.0 if "foot" in j else 5.0 if "hip" in j else 4.0) for j in GO2W_JOINTS},
        "lying_height": 0.12,
        "stand_waypoints": [("folded", 1.0), ("fix_stand", 1.0)],
    },
    # Everything below is what the robot runs, not what a simulator would like: the policy side
    # from the deploy.yaml a unitree_rl_lab policy is exported with (logs/rsl_rl/<run>/params),
    # the controller from unitree_rl_lab/deploy/robots/b2/config/config.yaml, and the model
    # from Unitree's URDF -- 74.6 kg, 200 N m at the hip and the thigh, 320 N m at the knee.
    "b2": {
        "scene": MODELS / "b2_scene.xml",
        "joints": B2_JOINTS,
        "default": B2_DEFAULT,
        # actions.JointPositionAction.scale: the hips move half as much as the other joints
        "action_scale": {j: 0.125 if "hip" in j else 0.25 for j in B2_JOINTS},
        "base_body": "base_link",
        # deploy.yaml stiffness and damping, the gains the motors get while the policy drives
        "kp": 160.0,
        "kd": 5.0,
        "decimation": 20,              # step_dt 0.02 s: 50 Hz policy over the 1 kHz loop
        "fall_height": 0.25,           # it stands at about 0.53 m
        "spawn_height": 0.58,
        "wheels": [],
        # 45 inputs: base_ang_vel x 0.25, projected_gravity, velocity_commands, joint_pos_rel,
        # joint_vel_rel x 0.05, last_action -- the order and scales of deploy.yaml
        "obs": [("base_ang_vel", 0.25), ("projected_gravity", 1.0), ("velocity_commands", 1.0),
                ("joint_pos", 1.0), ("joint_vel", 0.05), ("actions", 1.0)],
        # 47 inputs: the same and the gait clock of the Gait task (gait_phase of the deployment:
        # [sin, cos] of a phase that goes round once a period, from 0 when the policy takes over)
        "obs_47": [("base_ang_vel", 0.25), ("projected_gravity", 1.0), ("velocity_commands", 1.0),
                   ("joint_pos", 1.0), ("joint_vel", 0.05), ("actions", 1.0), ("gait_phase", 1.0)],
        "gait_period": 0.5,            # the Gait task's; deploy.yaml's gait_phase.params.period wins
        "command_limits": (1.0, 1.0, 1.0),      # commands.base_velocity.ranges of deploy.yaml
        "drive_limits": (0.6, 0.3, 0.8),
        "height_limits": None,
        # what the URDF gives each motor, which Isaac Lab enforces as the joint speed limit
        "velocity_limits": {j: 14.0 if "calf" in j else 23.0 for j in B2_JOINTS},
        # FixStand of config.yaml: from wherever the legs are to the folded pose in 1 s, then to
        # the stand in 2 s (ts [0, 1, 3]), with kp 400 and kd 8 on every joint
        "folded": {j: (0.0 if "hip" in j else 1.36 if "thigh" in j else -2.65) for j in B2_JOINTS},
        "fix_stand": {j: (0.0 if "hip" in j else 0.8 if "thigh" in j else -1.5) for j in B2_JOINTS},
        "stand_kp": {j: 400.0 for j in B2_JOINTS},
        "stand_kd": {j: 8.0 for j in B2_JOINTS},
        "damping_kd": {j: 10.0 for j in B2_JOINTS},      # Passive: kd 10
        "rest_kp": {j: 400.0 for j in B2_JOINTS},
        "rest_kd": {j: 8.0 for j in B2_JOINTS},
        "lying_height": 0.20,
        "stand_waypoints": [("folded", 1.0), ("fix_stand", 2.0)],
        # On the robot the policy takes the legs straight from FixStand ([0, 0.8, -1.5]), not from
        # its own default pose: pressing start enters State_RLBase, which only switches the gains
        # and starts the policy from a zero action. The harness does the same
        "policy_handover": "fix_stand",
        # State_RLBase drops to Passive once bad_orientation(env, 1.0) says the trunk is tilted
        # more than 1 rad, which is the only safety the deploy code has
        "tilt_cutoff": 1.0,
        # The walking of state 6 is this harness's, not Unitree's (see robot/gait.py), so its gains
        # are ours too: kp 400 / kd 8 stand the robot up on four legs, but sag 0.1 rad at the knee
        # doing it, and on the two legs of a trot they let 75 kg slide backwards and spin
        "walk_kp": {j: 1000.0 for j in B2_JOINTS},
        "walk_kd": {j: 20.0 for j in B2_JOINTS},
        "trot": {"PERIOD": 0.45, "STEP_HEIGHT": 0.08, "LIMITS": (0.6, 0.3, 0.6)},
    },
}
