"""Write the ``params/deploy.yaml`` of a run: what the robot needs to run its policy.

unitree_rl_lab's deployment code (``deploy/robots/<robot>``) reads it next to ``exported/policy.onnx``:
the gains, the default pose, the action scale and offset, and the observation terms in order with
their scales -- the policy is useless on the robot without it. tools/sim2sim reads it too, and stops
if the robot it simulates is not the one in the file.

It is written for a robot whose articulation config names its motors in the order of the SDK
(``joint_sdk_names``, see ``b2_locomotion/robot.py``), and everything in it is in that order, with
an identity ``joint_ids_map``. That is what the deployment code is right for: it reads the joints
through ``joint_ids_map`` but writes the actions without it, so a file in Isaac Lab's own joint
order would mix up the legs of a robot whose Isaac order is not the SDK's. Hence the checks: the
action and every joint observation must already be in the order of the SDK, or nothing is written.
"""

from __future__ import annotations

import os

import yaml

#: the observation terms unitree_rl_lab's deployment code knows how to build on the robot
DEPLOYABLE_OBSERVATIONS = {
    "base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_pos_rel",
    "joint_vel_rel", "last_action", "gait_phase",
}


def _round(value):
    """Three significant digits, as unitree_rl_lab writes them."""
    if isinstance(value, float):
        return float(f"{value:.3g}")
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return value


def _per_joint(tensor_or_float, ids, count):
    if isinstance(tensor_or_float, (int, float)):
        return [float(tensor_or_float)] * count
    return [float(v) for v in tensor_or_float[0, ids].detach().cpu().tolist()]


def deploy_cfg(env) -> dict | None:
    """The deploy.yaml of this environment, or None if its robot does not name its motors."""
    sdk_names = getattr(env.cfg.scene.robot, "joint_sdk_names", None)
    if not sdk_names:
        return None
    asset = env.scene["robot"]
    isaac_index = {name: i for i, name in enumerate(asset.data.joint_names)}
    ids = [isaac_index[name] for name in sdk_names]
    count = len(sdk_names)
    identity = list(range(count))

    cfg = {
        "joint_ids_map": identity,
        "step_dt": env.cfg.sim.dt * env.cfg.decimation,
        "stiffness": _per_joint(asset.data.default_joint_stiffness, ids, count),
        "damping": _per_joint(asset.data.default_joint_damping, ids, count),
        "default_joint_pos": _per_joint(asset.data.default_joint_pos, ids, count),
        "commands": {},
        "actions": {},
        "observations": {},
    }

    if hasattr(env.cfg.commands, "base_velocity"):
        ranges = env.cfg.commands.base_velocity.ranges.to_dict()
        cfg["commands"]["base_velocity"] = {"ranges": {k: list(v) for k, v in ranges.items() if v is not None}}

    for name, term in zip(env.action_manager.active_terms, env.action_manager._terms.values()):
        joints = list(getattr(term, "_joint_names", []))
        if joints != list(sdk_names):
            raise ValueError(f"action '{name}' drives {joints}, not the motors in the order of the SDK "
                             f"{list(sdk_names)}: the robot would get the wrong targets, so no deploy.yaml is written")
        entry = {
            "clip": [[float(lo), float(hi)] for lo, hi in term._clip[0].detach().cpu().tolist()]
            if term.cfg.clip is not None else None,
            "joint_names": list(sdk_names),
            "scale": _per_joint(term._scale, slice(None), count),
            "offset": _per_joint(term._offset, slice(None), count),
            "joint_ids": identity,
        }
        cfg["actions"][name] = entry

    names = env.observation_manager.active_terms["policy"]
    terms = env.observation_manager._group_obs_term_cfgs["policy"]
    # the sizes the manager measured: calling a term again would advance one that keeps a state
    # (the gait clock of the Gait task)
    dims = env.observation_manager.group_obs_term_dim["policy"]
    for name, term, dim in zip(names, terms, dims):
        # one step of the term, whose history the manager may have flattened into the same dimension
        stacked = term.history_length if term.history_length > 0 and term.flatten_history_dim else 1
        size = int(dim[-1]) // stacked
        # the deployment code looks a term up by its name, not by the function behind it
        if name not in DEPLOYABLE_OBSERVATIONS:
            print(f"[WARN] deploy.yaml: the deployment code has no observation called '{name}', "
                  "so the robot cannot run this policy as it is")
        params = {}
        for key, value in term.params.items():
            if key == "asset_cfg":
                if list(value.joint_names or []) != list(sdk_names) or not value.preserve_order:
                    raise ValueError(f"observation '{name}' does not read the joints in the order of the SDK "
                                     "(joint_names=SDK names, preserve_order=True), so no deploy.yaml is written")
                params[key] = {"name": value.name, "joint_names": list(sdk_names), "joint_ids": identity,
                               "preserve_order": True}
            else:
                params[key] = value
        # the observation manager turns a scale into a tensor, of one value or one per dimension
        scale = term.scale
        if scale is not None and not isinstance(scale, (int, float)):
            scale = scale.detach().cpu().tolist()
        if scale is None:
            scale = [1.0] * size
        elif isinstance(scale, (int, float)):
            scale = [float(scale)] * size
        else:
            scale = [float(v) for v in scale]
        cfg["observations"][name] = {
            "params": params,
            "clip": list(term.clip) if term.clip is not None else None,
            "scale": scale,
            "history_length": max(1, term.history_length),
        }
    return _round(cfg)


def export_deploy_cfg(env, log_dir: str, overwrite: bool = True) -> str | None:
    """Write ``<log_dir>/params/deploy.yaml``; returns its path, or None for a robot without one."""
    cfg = deploy_cfg(env)
    if cfg is None:
        return None
    path = os.path.join(log_dir, "params", "deploy.yaml")
    if os.path.exists(path) and not overwrite:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        yaml.safe_dump(cfg, file, default_flow_style=None, sort_keys=False)
    return path
