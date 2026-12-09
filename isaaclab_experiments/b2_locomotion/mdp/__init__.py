"""MDP terms of the B2 locomotion task: those of unitree_rl_lab's locomotion MDP.

The same two star imports unitree_rl_lab's ``tasks/locomotion/mdp`` starts with, so a term the
imported run took from Isaac Lab (``feet_air_time``, ``joint_pos_out_of_limit``, the tracking and
regularization terms) is the same function here, and then the five terms the run took from
unitree_rl_lab itself, and the velocity command of the Deploy tasks (``commands.py``), the gait
clock and gait rewards of the Gait task (``gait.py``) and unitree_rl_lab's observation terms
with those its run added (``observations.py``).
"""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from .rewards import *  # noqa: F401, F403
from .commands import *  # noqa: F401, F403
from .gait import *  # noqa: F401, F403
from .observations import *  # noqa: F401, F403
