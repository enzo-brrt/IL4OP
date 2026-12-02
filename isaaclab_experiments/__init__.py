"""IL4OP experiments.

Importing this package registers every task in gymnasium, so it must be imported
*after* the Isaac Sim application has been launched (the task configurations pull in
``isaaclab``, which needs the running simulator).
"""

__version__ = "1.0.0"

from isaaclab_experiments import anymal_c_planning  # noqa: F401
from isaaclab_experiments import go1_locomotion  # noqa: F401

import sys

#: task families that could not be registered, by the part of the task id that names them, and why
UNAVAILABLE: dict[str, str] = {}

# the Go2W tasks depend on robot_lab, which is not part of this repository
try:
    from isaaclab_experiments import go2w_locomotion  # noqa: F401
except ImportError as error:
    UNAVAILABLE["Unitree-Go2W"] = str(error)
    print(f"[WARN] Go2W tasks unavailable: {error}", file=sys.stderr)

# so do the B2 tasks, for the robot's description
try:
    from isaaclab_experiments import b2_locomotion  # noqa: F401
except ImportError as error:
    UNAVAILABLE["Unitree-B2"] = str(error)
    print(f"[WARN] B2 tasks unavailable: {error}", file=sys.stderr)


def require_task(task: str | None):
    """Stop with the reason when ``task`` is one of ours that could not be registered.

    Without it gymnasium only says that the environment does not exist, and suggests another one.
    """
    if task is None:
        return
    import gymnasium as gym

    if task in gym.registry:
        return
    for family, reason in UNAVAILABLE.items():
        if f"-{family}-" in task:
            print(f"[ERROR] {task} is not registered in this environment ({sys.executable}):\n{reason}",
                  file=sys.stderr, flush=True)
            sys.stdout.flush()
            # the shutdown of Isaac Sim turns a SystemExit into a status of 0, which a batch job
            # would report as a success: leave with 1 before it can
            import os

            os._exit(1)
