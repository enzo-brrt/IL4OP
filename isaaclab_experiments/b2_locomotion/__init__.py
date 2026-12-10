"""Unitree B2 locomotion tasks: the blind velocity task of the imported B2 policy.

``logs/rsl_rl/b2_blind_policy`` was trained in unitree_rl_lab. These tasks train the same policy
in IL4OP -- same observation, action, rewards, randomization and PPO settings -- on the B2 of
robot_lab's URDF (see ``robot.py`` for why that is the same robot), so they need robot_lab, as the
Go2W tasks do.

* ``IL4OP-Velocity-Flat-Unitree-B2-v0``   - flat floor: the imported policy's task
* ``IL4OP-Velocity-Rough-Unitree-B2-v0``  - the same on blind rough ground, with the terrain curriculum

and, to train a policy for the real robot (``deploy_env_cfg.py``: the same observation and action,
trained against what the robot and tools/sim2sim differ by):

* ``IL4OP-Velocity-Rough-Unitree-B2-Deploy-v0`` - flat, uneven and sloped ground, with the curriculum
* ``IL4OP-Velocity-Flat-Unitree-B2-Deploy-v0``  - the same on a flat floor

and the task of the gait-clock run ``logs/B2_deploy/gait_reward`` (``gait_env_cfg.py``: the imported
task with DC motors, a 2 Hz trot clock the policy observes, and a swing-height reward in time with it):

* ``IL4OP-Velocity-Flat-Unitree-B2-Gait-v0``    - flat floor

Every run also writes ``params/deploy.yaml``, which unitree_rl_lab's deployment code reads on the
robot and tools/sim2sim checks the robot it simulates against.
"""

import gymnasium as gym

try:
    import robot_lab.assets  # noqa: F401
except ImportError as error:
    raise ImportError(
        "isaaclab_experiments.b2_locomotion requires robot_lab, for the B2 description. Install it with:\n"
        "  ./setup.sh --with-robot-lab"
    ) from error

from . import agents

##
# Register Gym environments.
##

FLAT_ENV_ID = "IL4OP-Velocity-Flat-Unitree-B2-v0"
ROUGH_ENV_ID = "IL4OP-Velocity-Rough-Unitree-B2-v0"
FLAT_PLAY_ENV_ID = "IL4OP-Velocity-Flat-Unitree-B2-Play-v0"
ROUGH_PLAY_ENV_ID = "IL4OP-Velocity-Rough-Unitree-B2-Play-v0"
DEPLOY_FLAT_ENV_ID = "IL4OP-Velocity-Flat-Unitree-B2-Deploy-v0"
DEPLOY_ROUGH_ENV_ID = "IL4OP-Velocity-Rough-Unitree-B2-Deploy-v0"
DEPLOY_FLAT_PLAY_ENV_ID = "IL4OP-Velocity-Flat-Unitree-B2-Deploy-Play-v0"
DEPLOY_ROUGH_PLAY_ENV_ID = "IL4OP-Velocity-Rough-Unitree-B2-Deploy-Play-v0"
GAIT_FLAT_ENV_ID = "IL4OP-Velocity-Flat-Unitree-B2-Gait-v0"
GAIT_FLAT_PLAY_ENV_ID = "IL4OP-Velocity-Flat-Unitree-B2-Gait-Play-v0"

for env_id, module, env_cfg, runner_cfg in (
    (FLAT_ENV_ID, "velocity_env_cfg", "UnitreeB2FlatEnvCfg", "UnitreeB2FlatPPORunnerCfg"),
    (FLAT_PLAY_ENV_ID, "velocity_env_cfg", "UnitreeB2FlatEnvCfg_PLAY", "UnitreeB2FlatPPORunnerCfg"),
    (ROUGH_ENV_ID, "velocity_env_cfg", "UnitreeB2RoughEnvCfg", "UnitreeB2RoughPPORunnerCfg"),
    (ROUGH_PLAY_ENV_ID, "velocity_env_cfg", "UnitreeB2RoughEnvCfg_PLAY", "UnitreeB2RoughPPORunnerCfg"),
    (DEPLOY_FLAT_ENV_ID, "deploy_env_cfg", "UnitreeB2DeployFlatEnvCfg", "UnitreeB2DeployFlatPPORunnerCfg"),
    (DEPLOY_FLAT_PLAY_ENV_ID, "deploy_env_cfg", "UnitreeB2DeployFlatEnvCfg_PLAY", "UnitreeB2DeployFlatPPORunnerCfg"),
    (DEPLOY_ROUGH_ENV_ID, "deploy_env_cfg", "UnitreeB2DeployRoughEnvCfg", "UnitreeB2DeployRoughPPORunnerCfg"),
    (DEPLOY_ROUGH_PLAY_ENV_ID, "deploy_env_cfg", "UnitreeB2DeployRoughEnvCfg_PLAY", "UnitreeB2DeployRoughPPORunnerCfg"),
    (GAIT_FLAT_ENV_ID, "gait_env_cfg", "UnitreeB2GaitFlatEnvCfg", "UnitreeB2GaitFlatPPORunnerCfg"),
    (GAIT_FLAT_PLAY_ENV_ID, "gait_env_cfg", "UnitreeB2GaitFlatEnvCfg_PLAY", "UnitreeB2GaitFlatPPORunnerCfg"),
):
    gym.register(
        id=env_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{module}:{env_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{runner_cfg}",
        },
    )
