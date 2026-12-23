"""Left-right symmetry of the Go2W roll task, for the symmetry data augmentation of RSL-RL.

The Go2W is the same on its left and on its right. Seen in a mirror placed in the x-z plane of the base, a
sample of the training is still a possible sample: a robot that turns to the left becomes one that turns to the
right, and a roll to one side becomes a roll to the other side. With the data augmentation, RSL-RL trains the
policy on each collected sample and on its mirror image (Mittal et al. 2024, cited in Isaac Lab's
RslRlSymmetryCfg), so the policy learns the same behaviour on both sides. For example, told to drive straight
with no roll, it cannot keep turning to one side.

Mirror image of each quantity, in the base frame (x forward, y left, z up):
- linear velocity and projected gravity: y changes sign;
- angular velocity: the rates about x and z change sign;
- velocity command (vx, vy, wz): vy and wz change sign; height command: unchanged; roll command: changes sign;
- joints: each left joint takes the value of the right joint at the same place, and the reverse. The hips turn
  about x, so their value changes sign; thighs, calves and wheels turn about y and keep it (same axes on both
  sides in the model, and a symmetric default pose).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensordict import TensorDict

    from isaaclab.envs import ManagerBasedRLEnv

# sign of the mirror image of each observation term that is not a joint quantity
TERM_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
    "height_command": (1.0,),
    "roll_command": (-1.0,),
}
# observation terms with one value per joint: joints of the robot, or joints of the actions for "actions"
JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
SIDES = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}


def mirror_joints(joint_names: list[str]) -> tuple[list[int], list[float]]:
    """For each joint of the list, the index of its mirror joint in the same list and the sign of its mirror value."""
    index = [joint_names.index(SIDES[name[:2]] + name[2:]) for name in joint_names]
    sign = [-1.0 if "_hip_" in name else 1.0 for name in joint_names]
    return index, sign


def action_joint_names(env: ManagerBasedRLEnv) -> list[str]:
    """Joints of the action vector, in its order (the terms of the action manager one after the other)."""
    return [name for term in env.action_manager._terms.values() for name in term._joint_names]


def _observation_joint_names(env: ManagerBasedRLEnv, term_cfg) -> list[str]:
    robot = env.scene[term_cfg.params["asset_cfg"].name]
    ids = term_cfg.params["asset_cfg"].joint_ids
    if isinstance(ids, slice):
        return list(robot.joint_names)[ids]
    return [robot.joint_names[i] for i in ids]


def _group_mirror(env: ManagerBasedRLEnv, group: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Index and sign of each value of an observation group: mirror[:, i] = sign[i] * obs[:, index[i]]."""
    manager = env.observation_manager
    index, sign = [], []
    for name, dims, term_cfg in zip(
        manager.active_terms[group], manager.group_obs_term_dim[group], manager._group_obs_term_cfgs[group]
    ):
        start, size = len(index), dims[0]
        if name in TERM_SIGNS:
            term_index, term_sign = list(range(size)), list(TERM_SIGNS[name])
        elif name in JOINT_TERMS:
            names = action_joint_names(env) if name == "actions" else _observation_joint_names(env, term_cfg)
            term_index, term_sign = mirror_joints(names)
        else:
            raise ValueError(f"no mirror image defined for the observation term '{name}' of the group '{group}'")
        if len(term_index) != size or len(term_sign) != size:
            raise ValueError(f"the mirror image of '{name}' has {len(term_index)} values, the term has {size}")
        index += [start + i for i in term_index]
        sign += term_sign
    return torch.tensor(index, device=env.device), torch.tensor(sign, device=env.device)


def mirror_maps(env: ManagerBasedRLEnv) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Index and sign of the mirror image of each observation group and of the actions, built once per environment."""
    if not hasattr(env, "_go2w_mirror_maps"):
        maps = {group: _group_mirror(env, group) for group in env.observation_manager.active_terms}
        index, sign = mirror_joints(action_joint_names(env))
        maps["actions"] = (torch.tensor(index, device=env.device), torch.tensor(sign, device=env.device))
        env._go2w_mirror_maps = maps
    return env._go2w_mirror_maps


@torch.no_grad()
def compute_symmetric_states(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """Each sample followed by its mirror image: the batch size doubles (data augmentation function of RSL-RL)."""
    maps = mirror_maps(env.unwrapped)
    obs_aug = None
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in obs.keys():
            index, sign = maps[group]
            obs_aug[group][batch_size:] = obs[group][:, index] * sign
    actions_aug = None
    if actions is not None:
        index, sign = maps["actions"]
        actions_aug = torch.cat([actions, actions[:, index] * sign])
    return obs_aug, actions_aug
