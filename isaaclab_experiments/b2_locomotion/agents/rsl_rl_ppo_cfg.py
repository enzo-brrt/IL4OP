"""PPO for the B2 tasks: the settings of the imported run (``params/agent.yaml``)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class UnitreeB2FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    experiment_name = "unitree_b2_flat"
    # the actor reads what the robot measures, the critic also the base velocity it cannot
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        # no observation normalization: the exported policy is the bare network, as on the robot
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class UnitreeB2RoughPPORunnerCfg(UnitreeB2FlatPPORunnerCfg):
    experiment_name = "unitree_b2_rough"


@configclass
class UnitreeB2DeployRoughPPORunnerCfg(UnitreeB2FlatPPORunnerCfg):
    """PPO for the deploy tasks: the imported run's, with what makes a long run steadier.

    The observations are normalized by running statistics, which the exporter folds into
    policy.pt / policy.onnx, so the robot and tools/sim2sim still feed the policy the raw 45 numbers;
    the action noise is parameterized by its log, which cannot go negative.
    """

    max_iterations = 20000
    experiment_name = "unitree_b2_deploy_rough"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )


@configclass
class UnitreeB2DeployFlatPPORunnerCfg(UnitreeB2DeployRoughPPORunnerCfg):
    experiment_name = "unitree_b2_deploy_flat"


@configclass
class UnitreeB2GaitFlatPPORunnerCfg(UnitreeB2FlatPPORunnerCfg):
    """PPO for the Gait task: the settings of its run (``logs/B2_deploy/gait_reward/params/agent.yaml``),
    which are the imported run's."""

    experiment_name = "unitree_b2_gait_flat"
