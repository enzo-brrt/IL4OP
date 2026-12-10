"""The gait clock of the B2 Gait task and the rewards that read it.

Taken from the run ``logs/B2_deploy/gait_reward`` (a unitree_rl_lab run on another machine), whose
reward and observation files were sent with it. The code is the run's; what changed is the names
and one parameter, so that the clock is the one unitree_rl_lab's deployment code builds on the robot:

* the observation term is called ``gait_phase``, not ``clock``: the deployment looks a term up by
  its name, and ``gait_phase`` is the one it has (``deploy/include/isaaclab/envs/mdp/observations``);
* the clock takes its ``period`` in seconds (0.5 s) where the run gave a ``frequency`` (2 Hz), as
  ``gait_phase`` reads ``params["period"]`` from deploy.yaml.

The numbers the policy sees are the same: ``[sin 2 pi phi, cos 2 pi phi]``, ``phi`` advancing by
``step_dt / period`` at every step and starting from 0 when the episode does (on the robot, when
the policy takes over). The run's policy (``exported/policy.pt``) reads them unchanged.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.sensors import ContactSensor, RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

#: draw the target and the actual height of every foot of robot 0 (FootClearanceReward)
DEBUG_VIS = False


class GaitClock(ManagerTermBase):
    """The gait clock: ``[sin 2 pi phi, cos 2 pi phi]`` of a phase that goes round once a period.

    It also keeps what the gait rewards read: the phase of every leg (``foot_indices``) and how
    much each leg should be on the ground at that phase (``desired_contact_states``, 1 in stance,
    0 in swing, smoothed over ``kappa``). The legs are in the order [FL, FR, RL, RR].

    ``gait = (phase, offset, bound)`` sets their phase offsets to [phase + offset + bound, offset,
    bound, phase]: (0.5, 0, 0) is a trot, FL with RR and FR with RL.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        period: float = cfg.params.get("period", 0.5)
        phase, offset, bound = cfg.params.get("gait", (0.5, 0.0, 0.0))
        kappa: float = cfg.params.get("kappa", 0.07)

        self.step_frequency = 1.0 / period
        self.base_phase = torch.zeros((self._env.num_envs, 1), device=self._env.device)
        self.phase_offsets = (
            torch.tensor([phase + offset + bound, offset, bound, phase], device=self._env.device)
            .remainder(1.0)
            .unsqueeze(0)
        )
        self.foot_indices = self.phase_offsets.repeat(self._env.num_envs, 1)
        self.desired_contact_states = torch.zeros((self._env.num_envs, 4), device=self._env.device)
        self.smoothing_cdf = torch.distributions.normal.Normal(0.0, kappa).cdf
        self.dt = self._env.step_dt

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.base_phase[env_ids] = 0.0
        self.foot_indices[env_ids] = self.phase_offsets
        self.desired_contact_states[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        period: float = 0.5,
        gait: tuple[float, float, float] = (0.5, 0.0, 0.0),
        kappa: float = 0.07,
    ) -> torch.Tensor:
        # one step of the clock per call: the observation manager calls it once per environment step
        self.base_phase = torch.remainder(self.base_phase + self.dt * self.step_frequency, 1.0)
        self.foot_indices = torch.remainder(self.base_phase + self.phase_offsets, 1.0)

        fi = self.foot_indices
        self.desired_contact_states = self.smoothing_cdf(fi) * (1.0 - self.smoothing_cdf(fi - 0.5)) + self.smoothing_cdf(
            fi - 1.0
        ) * (1.0 - self.smoothing_cdf(fi - 1.5))

        angle = 2.0 * math.pi * self.base_phase
        return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)


def _gait_clock(env: ManagerBasedEnv, clock_term_name: str) -> GaitClock:
    """The clock the policy observes, which the gait rewards follow."""
    obs_mgr = env.observation_manager
    names = obs_mgr._group_obs_term_names["policy"]
    if clock_term_name not in names:
        raise ValueError(f"the gait rewards follow the policy's observation '{clock_term_name}', which it does not have")
    return obs_mgr._group_obs_term_cfgs["policy"][names.index(clock_term_name)].func


class FootClearanceReward(ManagerTermBase):
    """Squared error of every swinging foot from a triangular swing-height profile, scaled by the command.

    A foot in swing (phase 0.5 - 1) should rise to ``target_height`` at phase 0.75 and come down
    again; a foot in stance is not judged. The error is multiplied by the size of the command, so a
    robot asked to stand is not asked to lift its feet.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._debug_vis_handle = None
        self.clock = _gait_clock(env, cfg.params.get("clock_term_name", "gait_phase"))
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset: RigidObject = env.scene[self.asset_cfg.name]
        self.foot_radius: float = cfg.params.get("foot_radius", 0.032)
        self.target_heights = torch.zeros((self._env.num_envs, 4), device=self._env.device)
        self.set_debug_vis(DEBUG_VIS)

    def __del__(self) -> None:
        if getattr(self, "_debug_vis_handle", None) is not None:
            self._debug_vis_handle.unsubscribe()
            self._debug_vis_handle = None

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        target_height: float,
        desired_base_height: float,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg | None = None,
        foot_radius: float = 0.032,
        clock_term_name: str = "gait_phase",
    ) -> torch.Tensor:
        if sensor_cfg is not None:
            sensor: RayCaster = env.scene[sensor_cfg.name]
            ray_hits = sensor.data.ray_hits_w[..., 2]
            if torch.isnan(ray_hits).any() or torch.isinf(ray_hits).any() or torch.max(torch.abs(ray_hits)) > 1e6:
                adjusted_target_height = self.asset.data.root_link_pos_w[:, 2] - desired_base_height + target_height
            else:
                adjusted_target_height = target_height + torch.mean(ray_hits, dim=1)
        else:
            adjusted_target_height = torch.full((env.num_envs,), target_height, device=env.device)

        self.target_heights = self.compute_target_height(adjusted_target_height, self.clock.foot_indices, foot_radius)
        foot_z = self.asset.data.body_pos_w[:, asset_cfg.body_ids[0:4], 2]
        error = torch.square(foot_z - self.target_heights)
        command = torch.linalg.norm(env.command_manager.get_command("base_velocity")[:, :3], dim=1, keepdim=True)
        return torch.sum(error * (1.0 - self.clock.desired_contact_states) * command, dim=1)

    @staticmethod
    def compute_target_height(target_height: torch.Tensor, foot_indices: torch.Tensor, foot_radius: float = 0.032):
        """Height of the foot centre: the radius in stance, a triangle peaking at phase 0.75 in swing."""
        phases = 1.0 - torch.abs(1.0 - torch.clip((foot_indices * 2.0) - 1.0, 0.0, 1.0) * 2.0)
        return target_height.unsqueeze(1) * phases + foot_radius

    # -- debug drawing: the target (green) and the actual (blue) height of the feet of robot 0

    def set_debug_vis(self, debug_vis: bool) -> bool:
        self._set_debug_vis_impl(debug_vis)
        if debug_vis:
            if self._debug_vis_handle is None:
                import omni.kit.app

                app_interface = omni.kit.app.get_app_interface()
                self._debug_vis_handle = app_interface.get_post_update_event_stream().create_subscription_to_pop(
                    lambda event, obj=weakref.proxy(self): obj._debug_vis_callback(event)
                )
        elif self._debug_vis_handle is not None:
            self._debug_vis_handle.unsubscribe()
            self._debug_vis_handle = None
        return True

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if debug_vis:
            if not hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer = VisualizationMarkers(
                    GREEN_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Command/foot_clearance_goal")
                )
                self.current_vel_visualizer = VisualizationMarkers(
                    BLUE_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Command/foot_clearance_current")
                )
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        elif hasattr(self, "goal_vel_visualizer"):
            self.goal_vel_visualizer.set_visibility(False)
            self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event) -> None:
        if not self.asset.is_initialized:
            return
        foot_ids = self.asset_cfg.body_ids[0:4]
        base = self.asset.data.body_pos_w[0, foot_ids].clone()
        base[:, 2] = 0.0
        n = base.shape[0]
        target = self.target_heights[0] - self.foot_radius
        current = self.asset.data.body_pos_w[0, foot_ids, 2] - self.foot_radius
        target_scales = torch.ones((n, 3), device=self._env.device)
        current_scales = torch.ones((n, 3), device=self._env.device)
        target_scales[:, 0] = target
        current_scales[:, 0] = current
        target_pose, current_pose = base.clone(), base.clone()
        target_pose[:, 2] = target / 2.0
        current_pose[:, 2] = current / 2.0
        quat = torch.tensor([0.707, 0.0, -0.707, 0.0], device=self._env.device).repeat(n, 1)
        offset = torch.tensor([0.02, 0.0, 0.0], device=self._env.device)
        self.goal_vel_visualizer.visualize(target_pose + offset, quat, target_scales)
        self.current_vel_visualizer.visualize(current_pose - offset, quat, current_scales)


class GaitContactReward(ManagerTermBase):
    """Contact against the clock: force on a foot that should swing, slip of a foot that should stand.

    Not used by the Gait task (the run had it commented out); kept to be switched on.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self.clock = _gait_clock(env, cfg.params.get("clock_term_name", "gait_phase"))

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        sigma_force: float = 50.0,
        sigma_vel: float = 0.2,
        clock_term_name: str = "gait_phase",
    ) -> torch.Tensor:
        desired_contact = self.clock.desired_contact_states
        # all four feet down while the robot is asked to stand
        command = env.command_manager.get_command("base_velocity")[:, :3]
        standing = torch.linalg.norm(command, dim=1, keepdim=True) < 0.1
        desired_contact = torch.where(standing, torch.ones_like(desired_contact), desired_contact)

        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        force_sq = torch.sum(torch.square(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]), dim=-1)
        swing_penalty = (1.0 - desired_contact) * (1.0 - torch.exp(-force_sq / sigma_force**2))

        robot: RigidObject = env.scene[asset_cfg.name]
        vel_sq = torch.sum(torch.square(robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]), dim=-1)
        stance_penalty = desired_contact * (1.0 - torch.exp(-vel_sq / sigma_vel**2))
        return torch.sum(swing_penalty + stance_penalty, dim=1)
