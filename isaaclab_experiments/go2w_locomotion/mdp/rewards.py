"""Reward terms for the Go2W locomotion task with a commanded base height.

These terms were reconstructed from the resolved configuration of the
``unitree_go2w_flat_z`` training runs (``logs/rsl_rl/unitree_go2w_flat_z/*/params/env.yaml``)
after the original source was lost. Function names and parameters match the
runs exactly; the bodies follow the conventions of ``robot_lab``'s reward terms.

The terms after ``wheel_position_penalty`` are used by the commanded-roll task
(``flat_roll_env_cfg.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import stand_still

from .commands import base_quat_to_roll

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _upright_scale(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Fade a penalty out as the robot tips over, as done by robot_lab's reward terms."""
    return torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7


def base_height_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg | None = None,
    target_height: float | None = None,
    command_name: str | None = None,
) -> torch.Tensor:
    """Squared error between the base height and its target.

    The target is ``target_height`` when given, otherwise the value of the
    ``command_name`` command (see :class:`~.commands.UniformBaseHeightCommand`).
    With a height scanner the target is measured from the terrain under the base,
    so the term also works on rough terrain.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if target_height is not None:
        target = torch.full((env.num_envs,), target_height, device=env.device)
    else:
        target = env.command_manager.get_command(command_name)[:, 0]

    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        ray_hits = sensor.data.ray_hits_w[..., 2]
        if torch.isnan(ray_hits).any() or torch.isinf(ray_hits).any() or torch.max(torch.abs(ray_hits)) > 1e6:
            target = asset.data.root_pos_w[:, 2]
        else:
            target = target + torch.mean(ray_hits, dim=1)

    reward = torch.square(asset.data.root_pos_w[:, 2] - target)
    return reward * _upright_scale(env)


def go2w_joint_mirror(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    hip_reference_weight: float = 0.5,
    min_symmetry_scale: float = 0.25,
    yaw_max: float = 1.0,
) -> torch.Tensor:
    """Diagonal leg symmetry penalty for Go2W, relaxed while turning.

    Thigh and calf joints of diagonal legs (FR/RL and FL/RR) are penalised for
    differing, as in robot_lab's ``joint_mirror``. Hip joints are instead kept
    close to their default position, weighted by ``hip_reference_weight``, since
    mirrored hips are not meaningful for a wheeled stance. The whole penalty is
    scaled down linearly with the commanded yaw rate, from 1 at zero yaw to
    ``min_symmetry_scale`` at ``yaw_max`` and above.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    cache_name = "go2w_joint_mirror_cache"
    if getattr(env, cache_name, None) is None:
        pairs = [
            (asset.find_joints(["FR_thigh_joint", "FR_calf_joint"])[0], asset.find_joints(["RL_thigh_joint", "RL_calf_joint"])[0]),
            (asset.find_joints(["FL_thigh_joint", "FL_calf_joint"])[0], asset.find_joints(["RR_thigh_joint", "RR_calf_joint"])[0]),
        ]
        hips = asset.find_joints(".*_hip_joint")[0]
        setattr(env, cache_name, (pairs, hips))
    pairs, hips = getattr(env, cache_name)

    joint_pos = asset.data.joint_pos
    mirror_error = torch.zeros(env.num_envs, device=env.device)
    for left, right in pairs:
        mirror_error += torch.sum(torch.square(joint_pos[:, left] - joint_pos[:, right]), dim=-1)
    mirror_error /= len(pairs)

    hip_error = torch.sum(torch.square(joint_pos[:, hips] - asset.data.default_joint_pos[:, hips]), dim=-1)

    yaw_cmd = torch.abs(env.command_manager.get_command(command_name)[:, 2])
    symmetry_scale = torch.clamp(1.0 - yaw_cmd / yaw_max, min=min_symmetry_scale, max=1.0)

    reward = (mirror_error + hip_reference_weight * hip_error) * symmetry_scale
    return reward * _upright_scale(env)


def wheel_position_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Keep each wheel under its hip while the base height changes.

    Penalises the horizontal (base-frame x/y) offset between every wheel body in
    ``asset_cfg.body_names`` and the hip body of the same leg, so that lowering
    or raising the base folds the legs vertically instead of splaying the wheels.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    cache_name = "wheel_position_penalty_cache"
    if getattr(env, cache_name, None) is None:
        wheel_ids, wheel_names = asset.find_bodies(asset_cfg.body_names, preserve_order=True)
        hip_names = [name.replace("_foot", "_hip") for name in wheel_names]
        hip_ids = asset.find_bodies(hip_names, preserve_order=True)[0]
        setattr(env, cache_name, (wheel_ids, hip_ids))
    wheel_ids, hip_ids = getattr(env, cache_name)

    offset_w = asset.data.body_link_pos_w[:, wheel_ids] - asset.data.body_link_pos_w[:, hip_ids]
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, offset_w.shape[1], -1)
    offset_b = math_utils.quat_apply_inverse(quat.reshape(-1, 4), offset_w.reshape(-1, 3)).reshape(offset_w.shape)

    reward = torch.sum(torch.square(offset_b[..., :2]), dim=(1, 2))
    return reward * _upright_scale(env)


def _roll_scale(env: ManagerBasedRLEnv, roll_range: float = 0.4, min_scale: float = 0.1) -> torch.Tensor:
    """Reduce a penalty when a base roll is commanded."""
    if "base_roll" not in env.command_manager.active_terms:
        return torch.ones(env.num_envs, device=env.device)
    roll_cmd = env.command_manager.get_command("base_roll")[:, 0]
    return torch.clamp(1.0 - roll_cmd.abs() / roll_range, min_scale, 1.0)


def track_base_roll_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_roll: float | None = None,
    command_name: str | None = None,
) -> torch.Tensor:
    """Squared error between the base roll and its target.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if target_roll is not None:
        target = torch.full((env.num_envs,), target_roll, device=env.device)
    else:
        target = env.command_manager.get_command(command_name)[:, 0]

    roll = base_quat_to_roll(asset)
    error = math_utils.wrap_to_pi(roll - target)
    return torch.square(error)


def track_base_roll_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of the base roll command using exponential kernel."""
    asset: Articulation = env.scene[asset_cfg.name]
    target = env.command_manager.get_command(command_name)[:, 0]
    error = math_utils.wrap_to_pi(base_quat_to_roll(asset) - target)
    reward = torch.exp(-torch.square(error) / std**2)
    return reward * _upright_scale(env)


def upward_roll(
    env: ManagerBasedRLEnv, command_name: str | None = None, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """robot_lab's ``upward``, measured in the frame of the commanded base roll."""
    gravity = env.scene[asset_cfg.name].data.projected_gravity_b
    if command_name is None:
        return torch.square(1 - gravity[:, 2])
    roll_cmd = env.command_manager.get_command(command_name)[:, 0]
    gravity_z = torch.sin(roll_cmd) * gravity[:, 1] + torch.cos(roll_cmd) * gravity[:, 2]
    return torch.square(1 - gravity_z)


def wheel_action_still_penalty(
    env: ManagerBasedRLEnv, command_name: str, command_threshold: float, action_name: str = "joint_vel"
) -> torch.Tensor:
    """Penalize the wheel velocity actions when the velocity command is very small."""
    actions = env.action_manager.get_term(action_name).raw_actions
    reward = torch.sum(torch.abs(actions), dim=1)
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) < command_threshold
    return reward * _upright_scale(env)


def wheel_mean_still_penalty(
    env: ManagerBasedRLEnv, command_name: str, command_threshold: float, action_name: str = "joint_vel"
) -> torch.Tensor:
    """Penalize the mean of the wheel velocity actions when the velocity command is very small.
    """
    actions = env.action_manager.get_term(action_name).raw_actions
    reward = torch.square(torch.mean(actions, dim=1))
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) < command_threshold
    return reward * _upright_scale(env)


def wheel_turn_still_penalty(
    env: ManagerBasedRLEnv, command_name: str, command_threshold: float, action_name: str = "joint_vel"
) -> torch.Tensor:
    """Penalize the right-left difference of the wheel velocity actions when the velocity command is very small.
    """
    action_term = env.action_manager.get_term(action_name)

    cache_name = "wheel_turn_still_penalty_cache"
    if getattr(env, cache_name, None) is None:
        sides = [1.0 if name.startswith(("FR", "RR")) else -1.0 for name in action_term._joint_names]
        setattr(env, cache_name, torch.tensor(sides, device=env.device))
    sides = getattr(env, cache_name)

    reward = torch.square(torch.mean(action_term.raw_actions * sides, dim=1))
    reward *= torch.norm(env.command_manager.get_command(command_name), dim=1) < command_threshold
    return reward * _upright_scale(env)


def go2w_joint_mirror_roll(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    hip_reference_weight: float = 0.5,
    min_symmetry_scale: float = 0.25,
    yaw_max: float = 1.0,
) -> torch.Tensor:
    """``go2w_joint_mirror``, reduced when a base roll is commanded."""
    reward = go2w_joint_mirror(env, asset_cfg, command_name, hip_reference_weight, min_symmetry_scale, yaw_max)
    return reward * _roll_scale(env)


def wheel_position_penalty_roll(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """``wheel_position_penalty``, reduced when a base roll is commanded."""
    return wheel_position_penalty(env, asset_cfg) * _roll_scale(env)


def stand_still_roll(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
    roll_fade_range: float = 0.05,
    min_roll_scale: float = 0.1,
) -> torch.Tensor:
    """``stand_still`` from robot_lab, reduced when a base roll is commanded."""
    reward = stand_still(env, command_name, command_threshold, asset_cfg)
    return reward * _roll_scale(env, roll_fade_range, min_roll_scale)


def feet_distance_xy_penalty(
    env: ManagerBasedRLEnv,
    stance_width: float,
    stance_length: float,
    tolerance_x: float,
    tolerance_y: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize the distance of each wheel to its nominal stance position, in the base yaw frame.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    cur_footsteps_translated = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_link_pos_w[
        :, :
    ].unsqueeze(1)

    footsteps_in_body_frame = torch.zeros(env.num_envs, 4, 3, device=env.device)
    base_yaw_quat = math_utils.yaw_quat(asset.data.root_link_quat_w)
    for i in range(4):
        footsteps_in_body_frame[:, i, :] = math_utils.quat_apply(
            math_utils.quat_conjugate(base_yaw_quat), cur_footsteps_translated[:, i, :]
        )

    stance_width_tensor = stance_width * torch.ones([env.num_envs, 1], device=env.device)
    stance_length_tensor = stance_length * torch.ones([env.num_envs, 1], device=env.device)

    desired_xs = torch.cat(
        [stance_length_tensor / 2, stance_length_tensor / 2, -stance_length_tensor / 2, -stance_length_tensor / 2],
        dim=1,
    )
    desired_ys = torch.cat(
        [stance_width_tensor / 2, -stance_width_tensor / 2, stance_width_tensor / 2, -stance_width_tensor / 2], dim=1
    )

    stance_diff_x = torch.clamp(torch.abs(desired_xs - footsteps_in_body_frame[:, :, 0]) - tolerance_x, min=0.0)
    stance_diff_y = torch.clamp(torch.abs(desired_ys - footsteps_in_body_frame[:, :, 1]) - tolerance_y, min=0.0)

    reward = torch.sum(torch.square(stance_diff_x) + torch.square(stance_diff_y), dim=1)
    return reward * _upright_scale(env)
