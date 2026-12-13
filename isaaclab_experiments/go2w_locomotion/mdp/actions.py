"""Action terms for the Go2W locomotion task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions import JointVelocityAction
from isaaclab.envs.mdp.actions.actions_cfg import JointVelocityActionCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointVelocityAction(JointVelocityAction):
    """Wheel velocity targets sent with the delay of the leg action term.

    Adapted from ``DelayedJointPositionAction`` of go1_locomotion.
    """

    cfg: DelayedJointVelocityActionCfg

    def __init__(self, cfg: DelayedJointVelocityActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        max_delay = getattr(env.cfg.actions, cfg.legs_action_name).max_delay
        self._history = torch.zeros(max_delay + 1, self.num_envs, self.action_dim, device=self.device)
        self._envs = torch.arange(self.num_envs, device=self.device)
        self._cursor = 0
        self._legs = None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        index = slice(None) if env_ids is None else env_ids
        # a robot that has just been reset has no history: it is holding where it stands
        self._history[:, index] = 0.0

    def apply_actions(self):
        """Send the wheel targets of the step that the legs receive now."""
        # the action manager does not exist yet when its terms are built
        if self._legs is None:
            self._legs = self._env.action_manager.get_term(self.cfg.legs_action_name)
        self._cursor = (self._cursor + 1) % self._history.shape[0]
        self._history[self._cursor] = self._processed_actions
        late = (self._cursor - self._legs._delay) % self._history.shape[0]
        self._asset.set_joint_velocity_target(self._history[late, self._envs], joint_ids=self._joint_ids)


@configclass
class DelayedJointVelocityActionCfg(JointVelocityActionCfg):
    """Configuration of :class:`DelayedJointVelocityAction`."""

    class_type: type[ActionTerm] = DelayedJointVelocityAction

    legs_action_name: str = "joint_pos"
    """Name of the leg action term whose delay is used."""
