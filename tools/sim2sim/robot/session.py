"""A driving session: the robot, the viewer, the keyboard and the clock."""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from .controller import Controller
from .keyboard import Console, TerminalKeys
from .teleop import HELP, Teleop


class Readout:
    """The corner of the viewer: what the robot is told, what it does, and the clock it runs on.

    The command is the one the policy reads. The trunk's velocity is averaged over half a second, so
    a robot stepping in place reads as one standing. The policy period is measured in simulated time,
    and the steps per second on the wall clock: a machine that cannot keep up runs the simulation
    slower than real time, with the same 50 Hz of simulated time, so the robot does the same thing,
    only more slowly to watch.
    """

    PERIOD = 0.5

    def __init__(self, sim: "Sim2Sim", keys: str):
        self.sim, self.keys = sim, keys
        self.dt = sim.model.opt.timestep * sim.cfg["decimation"]
        self.velocity = deque(maxlen=round(self.PERIOD / self.dt))
        self.restart()

    def restart(self):
        self.steps, self.wall, self.sim_time = 0, time.time(), self.sim.data.time

    def update(self, viewer, controller: Controller, command: np.ndarray):
        import mujoco

        lin, ang = self.sim.base_velocity()
        self.velocity.append((lin[0], lin[1], ang[2]))
        self.steps += 1
        now = time.time()
        if now - self.wall < self.PERIOD:
            return
        simulated = self.sim.data.time - self.sim_time
        if simulated <= 0.0:          # the robot was reset, and its clock with it
            self.restart()
            return
        period = simulated / self.steps
        wall_rate = self.steps / (now - self.wall)
        self.restart()
        driven = controller.state in controller.DRIVEN
        v = np.mean(self.velocity, axis=0)
        rows = (
            ("state", controller.state),
            ("command", f"vx {command[0]:+.2f}  vy {command[1]:+.2f}  wz {command[2]:+.2f}" if driven else "-"),
            ("trunk", f"vx {v[0]:+.2f}  vy {v[1]:+.2f}  wz {v[2]:+.2f}   (0.5 s mean)"),
            ("control", f"every {1e3 * period:.1f} ms = {1.0 / period:.0f} Hz, "
                        f"{round(period / self.sim.model.opt.timestep)} physics steps of "
                        f"{1e3 * self.sim.model.opt.timestep:g} ms"),
            ("clock", f"{wall_rate:.1f} steps/s = {wall_rate * period:.2f} x real time"),
            ("keys", "this terminal: keep it focused" if self.keys == "terminal" else "the viewer window"),
        )
        viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                          "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)))


def follow(viewer, sim: "Sim2Sim"):
    """Point the viewer's camera at the trunk and keep it there as the robot walks away.

    The mouse still turns and zooms it; choosing Free in the viewer's camera menu lets it go.
    """
    import mujoco

    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = sim.base_id
        viewer.cam.distance = 3.0 * sim.model.stat.extent
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0


def teleoperate(sim: "Sim2Sim", height: float, mode: str = "sticky", keys: str = "terminal",
                speed: float = 1.0, roll: float = 0.0):
    import mujoco.viewer

    teleop = Teleop(sim.cfg, height, mode, roll=roll)
    controller = Controller(sim)
    controller.speed = speed
    sim.lie_down()
    dt = sim.model.opt.timestep * sim.cfg["decimation"]
    terminal = TerminalKeys()
    if keys == "terminal" and not terminal.usable:
        print("  this is not a terminal: reading the keys from the viewer window instead")
        keys = "viewer"
    print(HELP)
    print(f"  driving: {mode}   keys: {keys}   "
          f"up to {'/'.join(f'{l:.2g}' for l in controller.command_limits)} (vx, vy, wz)")
    if sim.policy is None:
        print("  no policy loaded: press 2 to stand the robot up, then 6 to walk it\n")
    else:
        print("  the robot starts lying down: press 2 to stand it up, then 3 for the policy"
              " or 6 to walk without one\n")

    console = Console()
    callback = teleop.key_callback if keys == "viewer" else None
    with terminal, mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=callback) as viewer:
        follow(viewer, sim)
        readout = Readout(sim, keys)
        next_frame = time.time()
        last_banner = 0.0
        while viewer.is_running() and not teleop.stop:
            if keys == "terminal":
                for key in terminal.poll():
                    teleop.key_callback(key)
            if teleop.reset:
                sim.lie_down()
                controller.__init__(sim)
                teleop.posture[:] = 0.0
                teleop.reset = False
                console.line("state: damping (robot reset)")
            if teleop.requested_state is not None:
                wanted = teleop.requested_state
                if wanted == controller.state and wanted in controller.DRIVEN:
                    wanted = controller.STAND   # asking again hands the legs back
                console.line(controller.request(wanted))
                teleop.posture[:] = controller.posture_target   # the controller may overrule it
                teleop.requested_state = None
            teleop.limits = controller.command_limits
            teleop.update(dt)
            if teleop.changed and time.time() - last_banner > 0.1:
                if controller.state in controller.DRIVEN or controller.state == controller.STAND:
                    console.inplace(teleop.banner())
                teleop.changed = False
                last_banner = time.time()

            # the keys move the trunk only while the controller is holding the robot for
            # its own sake; once the legs are being handed over they belong to whoever is
            # about to drive them, and a posture command would undo the squaring up
            handing_over = controller.pending is not None
            teleop.posture_mode = controller.state == controller.STAND and not handing_over
            if handing_over:
                teleop.posture[:] = 0.0
            controller.posture_target = teleop.posture
            sim.height_command = teleop.height
            sim.roll_command = teleop.roll
            message = controller.update(teleop.command)
            if message:
                console.line(message)
            readout.update(viewer, controller, teleop.command)
            viewer.sync()

            # keep the simulation in step with the wall clock, as the robot would be
            next_frame += dt
            time.sleep(max(0.0, next_frame - time.time()))
        console.close()
