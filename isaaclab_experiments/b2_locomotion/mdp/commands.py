"""The velocity command of the B2 Deploy tasks: Isaac Lab's, with the slow commands a joystick gives.

Isaac Lab draws every axis of the command uniformly over its range, so with ranges of +-1 a command
whose size is under 0.25 is drawn less than once in a hundred; the robots told to stand get exactly
zero. A policy trained so learns to stand below some speed and to walk above it, and nothing about
the speeds in between: on the robot those are the start and the end of every push of the stick.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class SlowVelocityCommand(UniformVelocityCommand):
    """``UniformVelocityCommand``, with a share of the robots given a slow command instead.

    A slow command is one of: a slow walk in a random direction, a slow turn on the spot, or both
    at once. It is held as drawn: a robot given one is neither a heading nor a standing robot.
    """

    cfg: SlowVelocityCommandCfg

    def __init__(self, cfg: SlowVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.is_slow_env = torch.zeros_like(self.is_standing_env)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        slow = torch.rand(n, device=self.device) < self.cfg.rel_slow_envs
        self.is_slow_env[env_ids] = slow
        ids = env_ids[slow]
        if len(ids) == 0:
            return
        self.is_heading_env[ids] = False
        self.is_standing_env[ids] = False

        m = len(ids)
        # half walk, a quarter turn, a quarter both
        kind = torch.rand(m, device=self.device)
        walks = kind < 0.75
        turns = kind >= 0.5
        low, high = self.cfg.slow_lin_vel
        speed = torch.empty(m, device=self.device).uniform_(low, high)
        angle = torch.empty(m, device=self.device).uniform_(-math.pi, math.pi)
        low, high = self.cfg.slow_ang_vel
        rate = torch.empty(m, device=self.device).uniform_(low, high)
        rate *= torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
        self.vel_command_b[ids, 0] = torch.where(walks, speed * torch.cos(angle), 0.0)
        self.vel_command_b[ids, 1] = torch.where(walks, speed * torch.sin(angle), 0.0)
        self.vel_command_b[ids, 2] = torch.where(turns, rate, 0.0)
        # inside the trained ranges, as every other command
        for axis, (low, high) in enumerate(
            (self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y, self.cfg.ranges.ang_vel_z)
        ):
            self.vel_command_b[ids, axis] = self.vel_command_b[ids, axis].clamp(low, high)


@configclass
class SlowVelocityCommandCfg(UniformVelocityCommandCfg):
    """``UniformVelocityCommandCfg`` with the share of slow commands and their sizes."""

    class_type: type = SlowVelocityCommand

    rel_slow_envs: float = 0.2
    """Share of the robots given a slow command at every draw."""

    slow_lin_vel: tuple[float, float] = (0.1, 0.4)
    """Speed of a slow walk, m/s, in any direction."""

    slow_ang_vel: tuple[float, float] = (0.1, 0.5)
    """Rate of a slow turn, rad/s, either way."""
