"""Where the tasks write their scratch files: a folder of the user's own, never a shared one.

Isaac Lab writes the robots it converts from URDF to ``/tmp/IsaacLab`` and caches terrains in
``/tmp/isaaclab/terrains``. On a machine several people use -- a cluster node -- the first of them
to run creates those folders and owns them, and every later job of anyone else fails with
"Permission denied". Under the temporary directory (``$TMPDIR``, or ``/tmp``) each user gets
``isaaclab-<user>`` instead.

Importing this module touches nothing: the folders are made by whoever writes into them.
"""

from __future__ import annotations

import getpass
import os
import tempfile


def user_tmp_dir(*parts: str) -> str:
    """``<temporary directory>/isaaclab-<user>/<parts...>``."""
    try:
        user = getpass.getuser()
    except Exception:  # no user name in the environment (some containers): fall back on the uid
        user = str(os.getuid())
    return os.path.join(tempfile.gettempdir(), f"isaaclab-{user}", *parts)


def converted_usd_dir(robot: str) -> str:
    """Where a robot converted from its URDF is written: one folder per process.

    Isaac Lab reuses a folder that already holds the same conversion, but two jobs of one user that
    start together on one node would write the same files at the same time, so each process converts
    into its own (it takes a second).
    """
    return user_tmp_dir("usd", f"{robot}_{os.getpid()}")


#: the terrain cache of the tasks that keep one
TERRAIN_CACHE_DIR = user_tmp_dir("terrains")
