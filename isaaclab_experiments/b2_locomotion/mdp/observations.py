"""Observation terms of unitree_rl_lab's locomotion MDP, with the two the Gait run's copy added.

Sent with the run ``logs/B2_deploy/gait_reward``. None of them is used by a B2 task here: the
Gait task's clock is ``gait.GaitClock``. ``gait_phase`` is unitree_rl_lab's own (a clock read from
the episode's step count); ``robot_mass`` and ``foot_contact_forces`` are privileged quantities a
critic could read, which the robot cannot measure.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor


def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    """``[sin 2 pi phi, cos 2 pi phi]`` of the phase of the episode's time in a period."""
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def robot_mass(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Total mass of the robot as built, (num_envs, 1)."""
    asset = env.scene[asset_cfg.name]

    total_mass = torch.sum(asset.data.default_mass, dim=-1, keepdim=True).to(device=env.device)

    # Broadcast to (num_envs, 1) if default_mass is a 1D tensor across bodies
    if total_mass.shape[0] != env.num_envs:
        total_mass = total_mass.expand(env.num_envs, 1)

    return total_mass


def foot_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces")) -> torch.Tensor:
    """Returns net contact force vectors for feet flattened into 1D: (N, num_feet * 3)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w.to(device=env.device)
    if sensor_cfg.body_ids is not None:
        net_forces = net_forces[:, sensor_cfg.body_ids, :]

    # Flatten from (N, num_bodies, 3) -> (N, num_bodies * 3)
    return net_forces.reshape(env.num_envs, -1)
