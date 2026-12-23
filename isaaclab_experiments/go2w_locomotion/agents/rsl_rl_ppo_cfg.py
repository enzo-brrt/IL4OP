from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_go2w.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2WFlatPPORunnerCfg,
    UnitreeGo2WRoughPPORunnerCfg,
)

from isaaclab_experiments.go2w_locomotion.mdp.symmetry import compute_symmetric_states


@configclass
class Go2WRoughPPORunnerCfg(UnitreeGo2WRoughPPORunnerCfg):
    pass


@configclass
class Go2WFlatPPORunnerCfg(UnitreeGo2WFlatPPORunnerCfg):
    pass


@configclass
class Go2WFlatZPPORunnerCfg(UnitreeGo2WFlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 100000
        self.experiment_name = "unitree_go2w_flat_z"


@configclass
class Go2WFlatRollPPORunnerCfg(UnitreeGo2WFlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 100000
        self.experiment_name = "unitree_go2w_flat_roll"
        # each sample is also learned in its left-right mirror image (see mdp/symmetry.py)
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, data_augmentation_func=compute_symmetric_states
        )


@configclass
class Go2WRoughRollPPORunnerCfg(UnitreeGo2WRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 100000
        self.experiment_name = "unitree_go2w_rough_roll"