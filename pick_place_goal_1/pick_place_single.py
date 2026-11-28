"""Goal 1: pick-and-place with the Franka (Isaac Sim 6.2), written as a robot class.

The FrankaRobot class has basic operations:
    move_to(point)   move the gripper (centre between the fingertips) to a point
    grasp()          close the fingers
    release()        open the fingers
    standby()        go to the standby point
    pick_up(object)  move above the object, lower, grasp, lift

Run from the Isaac Sim folder:
    ./python.sh ~/isaacsim_projects/pick_place_goal_1/pick_place_single.py
    ./python.sh ~/isaacsim_projects/pick_place_goal_1/pick_place_single.py --headless
"""

import sys

# Start Isaac Sim. This must come before any other Isaac Sim import.
from isaacsim import SimulationApp

HEADLESS = "--headless" in sys.argv
simulation_app = SimulationApp({"headless": HEADLESS})

import isaacsim.core.experimental.utils.app as app_utils

app_utils.enable_extension("isaacsim.robot_motion.examples")

import isaacsim.robot_motion.experimental.motion_generation as mg
import numpy as np
import warp as wp
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.experimental.utils import transform as transform_utils
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.cumotion import RmpFlowController, load_cumotion_supported_robot
from isaacsim.robot_motion.examples.manipulation import (
    GripperCommand,
    JointGripperController,
    ManipulationScenario,
)

DT = 1.0 / 60.0           # one physics step (s)
HOVER_HEIGHT = 0.20       # how far above an object or a destination the gripper hovers (m)
POSITION_TOLERANCE = 0.015  # a move is done when the gripper is this close to the point (m)
ANGLE_TOLERANCE = 0.12    # ...and its angle is this close (rad)
MOVE_TIMEOUT = 8.0        # give up on a move after this long (s)
GRIPPER_TIMEOUT = 3.0     # give up on opening/closing the fingers after this long (s)


def step() -> bool:
    """Advance one frame. Returns True if physics actually stepped (not paused)."""
    if not simulation_app.is_running():
        raise RuntimeError("the Isaac Sim window was closed")
    simulation_app.update()
    return app_utils.is_playing() and SimulationManager.is_simulating()


def above(point, height=HOVER_HEIGHT):
    """The point `height` metres above `point`."""
    return (point[0], point[1], point[2] + height)


class SimObject:
    """Something the robot can pick up: a cube now, later a substrate or a vial."""

    def __init__(self, name, path, prim):
        self.name = name
        self.path = path
        self.prim = prim

    def position(self):
        """Where the object's centre is right now (x, y, z in metres)."""
        return self.prim.get_world_poses()[0].numpy()[0].astype(np.float64)


class FrankaRobot:
    def __init__(self, standby_point=(0.35, 0.0, 0.40)):
        SimulationManager.setup_simulation(dt=DT, device="cpu")
        self.scenario = ManipulationScenario("franka", robot_prim_path="/World/robot")
        self.scenario.setup_scene()  # ground, light and the Franka
        self.config = self.scenario.robot_config
        self.standby_point = standby_point
        self.markers = []       # visual-only prims the motion planner must ignore
        self.held = None        # the object in the gripper, if any
        self.gripper = "open"
        self.target = None      # the point the gripper was last sent to
        self.t = 0.0            # controller clock (s)

    # ---- scene -----------------------------------------------------------
    def add_cube(self, name, position, size=0.05, color=(0.1, 0.3, 0.9)):
        """A cube with physics, its centre at `position`."""
        path = f"/World/{name}"
        shape = Cube(path, positions=[position], sizes=size, colors=[list(color)])
        prim = RigidPrim(shape.paths)
        GeomPrim(shape.paths, apply_collision_apis=True)
        return SimObject(name, path, prim)

    def add_marker(self, position, size=0.07):
        """A thin green pad on the ground at `position`. Visual only, no collision."""
        path = f"/World/Marker_{len(self.markers)}"
        Cube(path, positions=[(position[0], position[1], 0.0005)], sizes=1.0,
             scales=[size, size, 0.001], colors=[[0.1, 0.8, 0.1]])
        self.markers.append(path)

    def start(self):
        """Call once, after adding all objects: sets up the controllers and presses play."""
        # The motion planner now looks at the scene and treats every object as an obstacle
        self.scenario.initialize_world_binding(exclude_prim_paths=tuple(self.markers))

        tool_frame = self.config.tool.controller_frame
        arm = RmpFlowController(
            cumotion_robot=load_cumotion_supported_robot(self.config.name),
            cumotion_world_interface=self.scenario.world_interface,
            robot_joint_space=self.scenario.joint_space,
            robot_site_space=self.scenario.site_space,
            tool_frame=tool_frame,
        )
        g = self.config.gripper
        gripper_args = dict(
            robot_joint_space=self.scenario.joint_space, joint_names=g.joint_names,
            open_positions=g.open_positions, closed_positions=g.closed_positions,
            position_tolerance=g.position_tolerance, velocity_tolerance=g.velocity_tolerance,
            minimum_close_fraction=g.minimum_close_fraction,
        )
        self.fingers = {
            "open": JointGripperController(**gripper_args, command=GripperCommand.OPEN),
            "closed": JointGripperController(**gripper_args, command=GripperCommand.CLOSE),
        }
        # The arm and the fingers run together: one controller with the fingers open, one closed
        self.controllers = {
            state: mg.CombinedController([arm, fingers]) for state, fingers in self.fingers.items()
        }

        # The robot steers its hand, which sits above the fingertips. Work out, once, the hand
        # orientation and offset for a gripper pointing straight down (NVIDIA's own math).
        tool = self.config.tool
        self.hand_orientation_down = np.asarray(self.config.grasp_orientation, dtype=np.float64)
        inverse = transform_utils.quaternion_conjugate(
            np.asarray(tool.controller_to_grasp_orientation, dtype=np.float64), dtype=wp.float64, device="cpu"
        ).numpy().reshape(4)
        self.hand_offset = transform_utils.rotate_vectors_by_quaternion(
            -np.asarray(tool.controller_to_grasp_position, dtype=np.float64), inverse, dtype=wp.float64, device="cpu"
        ).numpy().reshape(3)
        self.hand_orientation = transform_utils.quaternion_multiplication(
            self.hand_orientation_down, inverse, dtype=wp.float64, device="cpu"
        ).numpy().reshape(4)

        simulation_app.update()
        app_utils.play()
        for _ in range(30):  # let everything settle for 0.5 s
            step()

    # ---- basic operations ------------------------------------------------
    def move_to(self, point):
        """Move the gripper (centre between the fingertips) to `point`, pointing down."""
        print(f"[{self.t:5.1f}s] move to ({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})")
        self.target = point
        self._run(MOVE_TIMEOUT, wait_for_fingers=False)

    def grasp(self):
        """Close the fingers where the gripper is now."""
        print(f"[{self.t:5.1f}s] grasp")
        self.gripper = "closed"
        self._run(GRIPPER_TIMEOUT, wait_for_fingers=True)

    def release(self):
        """Open the fingers where the gripper is now."""
        print(f"[{self.t:5.1f}s] release")
        self.gripper = "open"
        self._run(GRIPPER_TIMEOUT, wait_for_fingers=True)
        if self.held is not None:
            # The object is back on its own: the planner avoids it again
            self.scenario.set_planning_obstacles_enabled([self.held.path], True)
            self.held = None

    def standby(self):
        """Go to the standby point."""
        print(f"[{self.t:5.1f}s] standby")
        self.move_to(self.standby_point)

    # ---- combined operation ----------------------------------------------
    def pick_up(self, obj):
        """Move above the object, lower onto it, grasp it and lift it."""
        print(f"[{self.t:5.1f}s] pick up {obj.name}")
        start = obj.position()
        self.move_to(above(start))
        # From here the fingers touch the object, so the planner must stop avoiding it
        self.scenario.set_planning_obstacles_enabled([obj.path], False)
        self.held = obj
        self.move_to(start)
        self.grasp()
        self.move_to(above(start))
        if obj.position()[2] < start[2] + 0.05:
            raise RuntimeError(f"{obj.name} was not lifted: the grasp failed")

    # ---- the control loop behind every operation -------------------------
    def _run(self, timeout, wait_for_fingers):
        """Step the simulation until the gripper is at self.target (and, if asked, the
        fingers have finished opening or closing). Raises RuntimeError on timeout."""
        controller = self.controllers[self.gripper]
        fingers = self.fingers[self.gripper]
        hand_position = transform_utils.transform_local_to_world(
            self.hand_offset, np.asarray(self.target, dtype=np.float64), self.hand_orientation_down,
            dtype=wp.float64, device="cpu",
        ).numpy().reshape(3)
        setpoint = self._hand_setpoint(hand_position)

        if not controller.reset(self.scenario.read_robot_state(), setpoint, self.t):
            raise RuntimeError("the controller could not start")
        started = self.t
        close_since = None
        while True:
            if not step():
                continue  # paused in the GUI
            self.t += DT
            self.scenario.sync_world()
            state = self.scenario.read_robot_state()
            command = controller.forward(state, setpoint, self.t)
            if command is None:
                raise RuntimeError("the controller gave no command")
            self.scenario.apply_robot_state(command)

            distance, angle = self._hand_error(hand_position)
            if distance <= POSITION_TOLERANCE and angle <= ANGLE_TOLERANCE:
                close_since = self.t if close_since is None else close_since
            else:
                close_since = None
            arrived = close_since is not None and self.t - close_since >= 0.1
            fingers_done = not wait_for_fingers or (self.t - started >= 0.2 and fingers.is_complete(state))
            if arrived and fingers_done:
                return
            if self.t - started > timeout:
                raise RuntimeError(f"timed out after {timeout:.0f} s, {distance * 1000:.1f} mm from the target")

    def _hand_setpoint(self, hand_position):
        """Where the controller should put the hand, in the format it expects."""
        frame = self.config.tool.controller_frame
        return mg.RobotState(
            sites=mg.SpatialState.from_name(
                spatial_space=self.scenario.site_space,
                positions=([frame], wp.array([hand_position], dtype=wp.float32, device="cpu")),
                orientations=([frame], wp.array([self.hand_orientation], dtype=wp.float32, device="cpu")),
            )
        )

    def _hand_error(self, hand_position):
        """Distance (m) and angle (rad) between the hand and where it should be."""
        positions, orientations = self.scenario.read_tool_pose()
        distance = float(np.linalg.norm(positions[0] - hand_position))
        q = orientations[0] / np.linalg.norm(orientations[0])
        dot = abs(float(np.dot(q, self.hand_orientation)))
        return distance, 2.0 * float(np.arccos(min(1.0, dot)))


# ---------------------------------------------------------------------------
# Main: the task, step by step
# ---------------------------------------------------------------------------
CUBE_SIZE = 0.05
CUBE_START = (0.40, 0.20, CUBE_SIZE / 2)     # cube centre at the start (m)
DESTINATION = (0.40, -0.40, CUBE_SIZE / 2)   # where the cube centre should end up (m)


def main():
    robot = FrankaRobot()
    cube = robot.add_cube("Cube", CUBE_START, size=CUBE_SIZE)  # create the cube
    robot.add_marker(DESTINATION)                               # green pad at the destination
    robot.start()

    robot.pick_up(cube)                   # pick up
    robot.move_to(above(DESTINATION))     # move to the destination
    robot.move_to(DESTINATION)            # lower the cube onto it
    robot.release()                       # release the object
    robot.move_to(above(DESTINATION))     # lift the hand clear
    robot.standby()                       # go to standby

    error_mm = np.linalg.norm(cube.position()[:2] - np.array(DESTINATION[:2])) * 1000
    print(f"\nDone. The cube landed {error_mm:.1f} mm from the destination.")

    if not HEADLESS:
        print("Close the Isaac Sim window to exit.")
        while simulation_app.is_running():
            simulation_app.update()


try:
    main()
except RuntimeError as error:
    print("\nSTOPPED:", error)
finally:
    simulation_app.close()