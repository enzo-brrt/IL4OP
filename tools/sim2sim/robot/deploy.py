"""The deploy.yaml a policy was exported with, and whether this harness runs the robot it describes.

A run of unitree_rl_lab, or of an IL4OP task whose robot names its motors (the B2), writes
``params/deploy.yaml`` beside ``exported/``: the file the deployment code on the robot reads to run
the policy -- gains, default pose, action scale and offset, the observation terms in order with
their scales. When it is there, the harness holds the robot it simulates against it and refuses to
run on a mismatch, as a policy driven with another pose or other gains than the robot's says
nothing about the robot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

#: the names the deployment code gives the observation terms, and the harness's own
TERMS = {
    "base_lin_vel": "base_lin_vel", "base_ang_vel": "base_ang_vel", "projected_gravity": "projected_gravity",
    "velocity_commands": "velocity_commands", "joint_pos_rel": "joint_pos", "joint_vel_rel": "joint_vel",
    "last_action": "actions", "gait_phase": "gait_phase",
}


class _Loader(yaml.SafeLoader):
    """Reads the python tags unitree_rl_lab's exporter leaves in (tuples), as plain data."""


def _plain(loader, suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", _plain)


def find(policy_path: Path) -> Path | None:
    """``<run>/params/deploy.yaml`` for ``<run>/exported/policy.pt``, if the run has one."""
    path = Path(policy_path).resolve().parent.parent / "params" / "deploy.yaml"
    return path if path.is_file() else None


def load(path: Path) -> dict:
    with open(path) as file:
        return yaml.load(file, Loader=_Loader)


def mismatches(sim, deploy: dict) -> list[str]:
    """Every way the simulated robot differs from the one in the deploy.yaml."""
    problems = []

    def differ(what, ours, theirs, tolerance=2e-3):
        ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
        if ours.shape != theirs.shape or not np.allclose(ours, theirs, rtol=tolerance, atol=tolerance):
            problems.append(f"{what}: the harness has {np.round(ours, 4).tolist()}, the robot {np.round(theirs, 4).tolist()}")

    joints = list(sim.cfg["joints"])
    count = len(joints)
    if list(deploy.get("joint_ids_map", [])) != list(range(count)):
        problems.append(f"joint_ids_map is {deploy.get('joint_ids_map')}: the harness only runs policies whose "
                        "joints are in the order of the SDK (an identity map)")
    differ("step_dt", sim.model.opt.timestep * sim.cfg["decimation"], deploy["step_dt"])
    differ("stiffness (kp)", sim.kp, deploy["stiffness"])
    differ("damping (kd)", sim.kd, deploy["damping"])
    differ("default_joint_pos", sim.default, deploy["default_joint_pos"])

    actions = deploy.get("actions", {})
    if list(actions) != ["JointPositionAction"]:
        problems.append(f"actions are {list(actions)}: the harness knows one JointPositionAction")
    else:
        action = actions["JointPositionAction"]
        if action.get("joint_names") and list(action["joint_names"]) != joints:
            problems.append(f"the action drives {action['joint_names']}, the harness {joints}")
        differ("action scale", sim.action_scale, action["scale"])
        differ("action offset", sim.default, action["offset"])

    deployed = [(TERMS.get(name, name), np.asarray(term["scale"], float)) for name, term in deploy["observations"].items()]
    if [name for name, _ in deployed] != [name for name, _ in sim.obs_spec]:
        problems.append(f"observation terms: the harness builds {[n for n, _ in sim.obs_spec]}, "
                        f"the robot {[n for n, _ in deployed]}")
    else:
        for (name, scale), (_, theirs) in zip(sim.obs_spec, deployed):
            differ(f"scale of '{name}'", np.full(theirs.shape, scale), theirs)
        for name, term in deploy["observations"].items():
            if int(term.get("history_length", 1)) != 1:
                problems.append(f"'{name}' has a history of {term['history_length']}: the harness builds one step")

    ranges = deploy.get("commands", {}).get("base_velocity", {}).get("ranges")
    if ranges:
        trained = [max(abs(v) for v in ranges[k]) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]
        differ("command limits", sim.cfg["command_limits"], trained)
    return problems


def check(sim, policy_path: Path) -> Path | None:
    """Stop if the policy's deploy.yaml describes another robot; returns the file that was checked."""
    path = find(policy_path)
    if path is None:
        return None
    deploy = load(path)
    # the period of a gait clock is the robot's, as the deployment reads it from this file
    period = deploy["observations"].get("gait_phase", {}).get("params", {}).get("period")
    if period is not None:
        sim.gait_period = float(period)
    problems = mismatches(sim, deploy)
    if problems:
        raise SystemExit(f"{path} describes a different robot from the '{sim.robot}' of robot/specs.py:\n  "
                         + "\n  ".join(problems)
                         + "\nThe harness runs a policy the way the robot would, so it does not guess: "
                           "update robot/specs.py, or pass --no_deploy_check to run it anyway.")
    return path
