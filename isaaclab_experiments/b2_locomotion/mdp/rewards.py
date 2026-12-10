# Copyright (c) 2024-2026 Ziqi Fan (robot_lab), Unitree Robotics (unitree_rl_lab)
# SPDX-License-Identifier: Apache-2.0
"""The reward terms the imported B2 run took from its copy of unitree_rl_lab.

The run's ``params/env.yaml`` names them (``unitree_rl_lab.tasks.locomotion.mdp.rewards:<name>``)
with their parameters, but not their code, and three of them are not in the published
unitree_rl_lab. Those three have the name and the exact signature of robot_lab's terms of the same
purpose -- ``base_height`` is robot_lab's ``base_height_l2``, down to the optional height sensor
the run's configuration left commented out -- and are copied from robot_lab 2.3.2 here.
``joint_mirror`` and ``stand_still`` are unitree_rl_lab's own.

The last three terms are IL4OP's, for the deploy tasks (``deploy_env_cfg.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _upright(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 while the robot is upright, fading to 0 as it tips over: robot_lab's scaling of its penalties."""
    return torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7


# -- robot_lab 2.3.2 (tasks/manager_based/locomotion/velocity/mdp/rewards.py)


def base_height(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Squared distance of the base from its target height (robot_lab's ``base_height_l2``).

    On flat ground the target is a height in the world frame; given a height scanner, it is taken
    above the mean of the ground it sees.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        ray_hits = sensor.data.ray_hits_w[..., 2]
        if torch.isnan(ray_hits).any() or torch.isinf(ray_hits).any() or torch.max(torch.abs(ray_hits)) > 1e6:
            adjusted_target_height = asset.data.root_link_pos_w[:, 2]
        else:
            adjusted_target_height = target_height + torch.mean(ray_hits, dim=1)
    else:
        adjusted_target_height = target_height
    reward = torch.square(asset.data.root_pos_w[:, 2] - adjusted_target_height)
    return reward * _upright(env)


def feet_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Squared distance of a moving foot from the target clearance, weighted by how fast it moves."""
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    foot_velocity_tanh = torch.tanh(
        tanh_mult * torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)
    )
    reward = torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1)
    # nothing while the robot is asked to stand
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward * _upright(env)


def feet_slide(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Horizontal speed of the feet on the ground, relative to the trunk and in its frame."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w[:, :].unsqueeze(1)
    foot_vel_b = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        foot_vel_b[:, i, :] = math_utils.quat_apply_inverse(asset.data.root_quat_w, foot_vel[:, i, :])
    foot_lateral_vel = torch.sqrt(torch.sum(torch.square(foot_vel_b[:, :, :2]), dim=2)).view(env.num_envs, -1)
    reward = torch.sum(foot_lateral_vel * contacts, dim=1)
    return reward * _upright(env)


# -- unitree_rl_lab (tasks/locomotion/mdp/rewards.py)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Distance of every joint from its default while the command is (nearly) zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)


def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    """Squared difference between the joints of diagonal legs, which a trot moves together."""
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    for joint_pair in env.joint_mirror_joints_cache:
        reward += torch.sum(
            torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    return reward


# -- IL4OP, for the deploy tasks: heights measured from the feet on the ground, which mean the same
# thing on a slope or a bump as on a flat floor and need no height scanner


def _stance_height(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, threshold: float):
    """Mean height of the feet on the ground, and whether any is: the ground under the robot."""
    asset: Articulation = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    down = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > threshold
    feet_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    count = down.sum(dim=1)
    ground = (feet_z * down).sum(dim=1) / count.clamp(min=1)
    return ground, count > 0, feet_z


def base_height_above_feet(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Squared error of the trunk's height above the feet that are down (foot centres), not above z = 0.

    ``asset_cfg.body_names`` and ``sensor_cfg.body_names`` must list the same feet, in the same order.
    """
    ground, any_down, _ = _stance_height(env, asset_cfg, sensor_cfg, threshold)
    asset: Articulation = env.scene[asset_cfg.name]
    height = asset.data.root_link_pos_w[:, 2] - ground
    return torch.square(height - target_height) * any_down * _upright(env)


def feet_clearance_above_stance(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
    threshold: float = 1.0,
) -> torch.Tensor:
    """``feet_height`` with the clearance of a moving foot taken above the feet on the ground."""
    ground, any_down, feet_z = _stance_height(env, asset_cfg, sensor_cfg, threshold)
    asset: Articulation = env.scene[asset_cfg.name]
    error = torch.square(feet_z - ground.unsqueeze(1) - target_height)
    moving = torch.tanh(tanh_mult * torch.linalg.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = torch.sum(error * moving, dim=1) * any_down
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward * _upright(env)


def feet_slip(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    foot_radius: float = 0.032,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Speed over the ground of the feet that are on it: how fast they slip.

    robot_lab's ``feet_slide`` (above) takes a foot's velocity relative to the trunk, which for a
    foot planted on the ground is the trunk's own: it charges for walking, 0.2 a second for every
    m/s on the B2, and nothing for a foot that slides along with the trunk. Here it is the velocity
    of the point of the foot that touches the ground, under the centre of its ball, so that a foot
    rolling as the leg swings over it does not count either; and only feet pressed on the ground
    now, not in the last physics steps, so that a foot lifting off does not count its swing.

    ``asset_cfg.body_names`` and ``sensor_cfg.body_names`` must list the same feet, in the same order.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    down = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > threshold
    asset: Articulation = env.scene[asset_cfg.name]
    spin = asset.data.body_ang_vel_w[:, asset_cfg.body_ids]
    below = torch.tensor([0.0, 0.0, -foot_radius], device=env.device).expand_as(spin)
    point = asset.data.body_lin_vel_w[:, asset_cfg.body_ids] + torch.cross(spin, below, dim=-1)
    return torch.sum(torch.linalg.norm(point[..., :2], dim=-1) * down, dim=1) * _upright(env)
