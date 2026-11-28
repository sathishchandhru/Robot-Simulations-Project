"""function_file.py: reusable Franka building blocks (Isaac Sim 6.2).

Scripts in other folders (for example pick_place_goal_1/move_robot.py) import it:

    from function_file import FrankaRobot

Import this file only AFTER the script has started SimulationApp, because
Isaac Sim modules cannot be imported before that.

What is in here:
    SimObject    something the robot can pick up (a cube now, later a substrate or a vial)
    FrankaRobot  the robot and its basic operations:
                 add_cube, add_marker, start,
                 go_to_place, go_to, go_home, move_to, grasp, release
"""

import isaacsim.core.experimental.utils.app as app_utils

app_utils.enable_extension("isaacsim.robot_motion.examples")
app_utils.enable_extension("isaacsim.core.experimental.materials")

import isaacsim.robot_motion.experimental.motion_generation as mg
import numpy as np
import warp as wp
from isaacsim.core.experimental.materials import RigidBodyMaterial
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

# ---------------------------------------------------------------------------
# Robot settings
# ---------------------------------------------------------------------------
DT = 1.0 / 60.0             # one physics step (s)
HOVER_HEIGHT = 0.20         # travel height above a place (m)
LOW = 0.15                  # below this height the robot rises before travelling (m)
NEAR = 0.03                 # an object within 3 cm of a place counts as being at it (m)
POSITION_TOLERANCE = 0.015  # a move counts as done when the hand is this close (m)
ANGLE_TOLERANCE = 0.12      # ...and its angle is this close (rad)
MOVE_TIMEOUT = 8.0          # give up on a move after this long (s)
GRIPPER_TIMEOUT = 3.0       # give up on opening/closing the fingers after this long (s)
HOME_SPEED = 0.8            # joint speed when going home (rad/s)
SETTLE_TIMEOUT = 2.0        # fix 2: longest wait for the arm to stop creeping at a place (s)
OBJECT_FRICTION = 1.0       # fix 1: friction of the objects' surface (rubber-like grip)


def above(point, height=HOVER_HEIGHT):
    return (point[0], point[1], point[2] + height)


class SimObject:
    """Something the robot can pick up: a cube now, later a substrate or a vial."""

    def __init__(self, name, path, prim):
        self.name = name
        self.path = path
        self.prim = prim

    def position(self):
        return self.prim.get_world_poses()[0].numpy()[0].astype(np.float64)

    def tilt(self):
        """How far the object is tipped over from upright (degrees)."""
        _, x, y, _ = self.prim.get_world_poses()[1].numpy()[0]  # quaternion w, x, y, z
        return float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))))


class FrankaRobot:
    def __init__(self, simulation_app):
        self.app = simulation_app
        SimulationManager.setup_simulation(dt=DT, device="cpu")
        self.scenario = ManipulationScenario("franka", robot_prim_path="/World/robot")
        self.scenario.setup_scene()  # ground, light and the Franka
        self.robot = self.scenario.articulation
        self.config = self.scenario.robot_config
        self.objects = []
        self.markers = []        # visual-only prims the motion planner must ignore
        self.ignored = []        # objects the planner currently does not avoid
        self.held = None         # the object in the gripper, if any
        self.gripper = "open"
        self.target = None       # where the fingertips were last sent (None = at home)
        self.target_label = None
        self.t = 0.0             # controller clock (s)
        self.grip_material = None

    # ---- time ------------------------------------------------------------
    def step(self):
        """Advance one frame. Returns True if physics actually stepped (not paused)."""
        if not self.app.is_running():
            raise RuntimeError("the Isaac Sim window was closed")
        self.app.update()
        return app_utils.is_playing() and SimulationManager.is_simulating()

    def wait(self, seconds):
        steps = 0
        while steps < round(seconds / DT):
            if self.step():
                steps += 1

    # ---- scene -----------------------------------------------------------
    def add_cube(self, name, position, size=0.05):
        path = f"/World/{name}"
        shape = Cube(path, positions=[position], sizes=size, colors=[[0.1, 0.3, 0.9]])
        prim = RigidPrim(shape.paths)
        GeomPrim(shape.paths, apply_collision_apis=True).apply_physics_materials(self._grip_material())
        obj = SimObject(name, path, prim)
        self.objects.append(obj)
        return obj

    def add_marker(self, position, size=0.07):
        """A thin green pad on the ground. Visual only, no collision."""
        path = f"/World/Marker_{len(self.markers)}"
        Cube(path, positions=[(position[0], position[1], 0.0005)], sizes=1.0,
             scales=[size, size, 0.001], colors=[[0.1, 0.8, 0.1]])
        self.markers.append(path)

    def _grip_material(self):
        """Fix 1: one high-friction surface shared by everything the robot picks up.
        'max' makes a contact use the higher of the two frictions, so the fingers'
        own surface cannot lower it."""
        if self.grip_material is None:
            self.grip_material = RigidBodyMaterial(
                "/World/GripMaterial", static_frictions=[OBJECT_FRICTION], dynamic_frictions=[OBJECT_FRICTION]
            )
            self.grip_material.set_combine_modes(frictions="max")
        return self.grip_material

    def start(self):
        """Call once, after adding all objects: sets up the controllers and presses play."""
        self.scenario.initialize_world_binding(exclude_prim_paths=tuple(self.markers))
        arm = RmpFlowController(
            cumotion_robot=load_cumotion_supported_robot(self.config.name),
            cumotion_world_interface=self.scenario.world_interface,
            robot_joint_space=self.scenario.joint_space,
            robot_site_space=self.scenario.site_space,
            tool_frame=self.config.tool.controller_frame,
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
        # Arm and fingers run together during a move: fingers stay open or closed
        self.controllers = {
            state: mg.CombinedController([arm, fingers]) for state, fingers in self.fingers.items()
        }
        self.finger_index = [self.scenario.joint_space.index(n) for n in g.joint_names]

        # The robot steers its hand, which sits above the fingertips. Work out, once, the hand
        # orientation and offset for a gripper pointing straight down (NVIDIA's own math).
        tool = self.config.tool
        self.down = np.asarray(self.config.grasp_orientation, dtype=np.float64)
        inverse = transform_utils.quaternion_conjugate(
            np.asarray(tool.controller_to_grasp_orientation, dtype=np.float64), dtype=wp.float64, device="cpu"
        ).numpy().reshape(4)
        self.hand_offset = transform_utils.rotate_vectors_by_quaternion(
            -np.asarray(tool.controller_to_grasp_position, dtype=np.float64), inverse, dtype=wp.float64, device="cpu"
        ).numpy().reshape(3)
        self.hand_orientation = transform_utils.quaternion_multiplication(
            self.down, inverse, dtype=wp.float64, device="cpu"
        ).numpy().reshape(4)

        self.app.update()
        app_utils.play()
        self.wait(0.5)

        # How hard the fingers can squeeze (tells us whether to grip more firmly later)
        stiffness = self.robot.get_dof_gains(dof_indices=self.finger_index)[0].numpy().reshape(-1)
        max_force = self.robot.get_dof_max_efforts(dof_indices=self.finger_index).numpy().reshape(-1)
        print(f"Finger drives: stiffness {', '.join(f'{v:g}' for v in stiffness)}, "
              f"max force {', '.join(f'{v:g}' for v in max_force)} N")

    # ---- operations ------------------------------------------------------
    def go_to_place(self, name, point):
        """Rise if low, travel above the place, lower to object height, wait to settle."""
        others = [o for o in self._objects_at(point) if o is not self.held]
        if others and self.held is not None:
            raise RuntimeError(f"{name} already has {others[0].name} on it")
        if others and self.gripper == "closed":
            raise RuntimeError(f"the fingers are closed: release first, then move down to {others[0].name}")
        self._rise()
        self.move_to(above(point), f"above {name}")
        for obj in others:  # the fingers will go around it, so the planner must not avoid it
            self._ignore(obj)
        self.move_to(point, name, settle=True)

    def go_to(self, name, point):
        """Rise if low, then go to the point (e.g. common_stby)."""
        self._rise()
        self.move_to(point, name)

    def go_home(self):
        """Rise if low, then turn every arm joint back to its start angle."""
        self._rise()
        print("  moving the joints to home")
        current = self.robot.get_dof_positions().numpy().reshape(-1).astype(np.float32)
        goal = current.copy()
        for joint, angle in self.config.default_joint_positions:
            goal[self.scenario.joint_space.index(joint)] = angle
        g = self.config.gripper
        for i, value in zip(self.finger_index, g.open_positions if self.gripper == "open" else g.closed_positions):
            current[i] = goal[i] = value  # the fingers keep their current command
        self.robot.set_dof_velocity_targets(np.zeros((1, goal.size), dtype=np.float32))
        steps = max(60, int(np.ceil(np.max(np.abs(goal - current)) / HOME_SPEED / DT)))
        done = 0
        while done < steps:  # small steps, so the joints turn smoothly
            if self.step():
                done += 1
                self.t += DT
                self.robot.set_dof_position_targets((current + (goal - current) * done / steps).reshape(1, -1))
        self.wait(0.5)
        self.target = None
        self.target_label = "home"
        print("    at home")

    def move_to(self, point, label, settle=False):
        """Move the fingertips to `point`, gripper pointing down.
        settle=True: afterwards, wait until the arm has stopped creeping (fix 2)."""
        print(f"  moving to {label}")
        self.target = tuple(point)
        self.target_label = label
        self._run()
        self._print_fingertips("arrived")
        if settle:
            seconds = self._settle()
            self._print_fingertips(f"after settling {seconds:.1f} s")

    def grasp(self):
        print("  closing the fingers")
        self._move_fingers("closed")
        opening = self.robot.get_dof_positions().numpy().reshape(-1)[self.finger_index]
        candidates = self._objects_at(self.target) if self.target is not None else []
        if candidates and opening.max() > 0.003:  # fingers stopped on something
            self.held = candidates[0]
            print(f"    holding {self.held.name}")
            self._print_object_in_gripper()
        else:
            print("    nothing in the gripper")

    def release(self):
        if self.held is not None:
            print("  before opening:")
            self._print_object_in_gripper()
        print("  opening the fingers")
        self._move_fingers("open")
        if self.held is None:
            print("    fingers open")
            return
        obj, self.held = self.held, None
        self.wait(0.3)  # let it come to rest
        x, y, z = obj.position()
        if self.target is None or self.target[2] > LOW:  # let go in the air
            print(f"    dropped {obj.name}; it is now at ({x:.3f}, {y:.3f}, {z:.3f})")
            return
        dx, dy = (x - self.target[0]) * 1000, (y - self.target[1]) * 1000
        print(f"    released {obj.name} on {self.target_label}, {np.hypot(dx, dy):.1f} mm from its centre "
              f"(x {dx:+.1f} mm, y {dy:+.1f} mm)")

    # ---- measurements ----------------------------------------------------
    def _fingertips(self):
        """Where the centre between the fingertips really is now (x, y, z)."""
        positions, orientations = self.scenario.read_tool_pose()
        return transform_utils.transform_local_to_world(
            np.asarray(self.config.tool.controller_to_grasp_position, dtype=np.float64),
            np.asarray(positions[0], dtype=np.float64), np.asarray(orientations[0], dtype=np.float64),
            dtype=wp.float64, device="cpu",
        ).numpy().reshape(3)

    def _gripper_tilt(self):
        """How far the gripper leans from pointing straight down (degrees)."""
        positions, _ = self.scenario.read_tool_pose()
        axis = self._fingertips() - np.asarray(positions[0], dtype=np.float64).reshape(3)  # hand -> fingertips
        return float(np.degrees(np.arccos(np.clip(-axis[2] / np.linalg.norm(axis), -1.0, 1.0))))

    def _print_fingertips(self, when):
        tip = self._fingertips()
        sideways_mm = np.hypot(tip[0] - self.target[0], tip[1] - self.target[1]) * 1000
        height_mm = (tip[2] - self.target[2]) * 1000
        print(f"    {when}: fingertips {sideways_mm:.1f} mm sideways and {height_mm:+.1f} mm "
              f"in height from the target (+ = above)")

    def _print_object_in_gripper(self):
        """Where the held object sits between the fingers. With the gripper pointing
        down, the fingers close along y."""
        dx, dy = (self.held.position()[:2] - self._fingertips()[:2]) * 1000
        print(f"    {self.held.name} sits {np.hypot(dx, dy):.1f} mm off-centre in the gripper "
              f"(x {dx:+.1f} mm along the finger pads, y {dy:+.1f} mm in the closing direction)")
        print(f"    {self.held.name} tipped {self.held.tilt():.1f}°, "
              f"gripper tilted {self._gripper_tilt():.1f}° from straight down")

    # ---- inner workings --------------------------------------------------
    def _settle(self):
        """Fix 2: a move counts as done within 15 mm, but the arm keeps creeping toward
        its last command after that. Wait until the fingertips move less than 0.1 mm
        in 0.1 s, or SETTLE_TIMEOUT. Returns the time waited (s)."""
        waited = 0.0
        while waited < SETTLE_TIMEOUT:
            before = self._fingertips()
            self.wait(0.1)
            waited += 0.1
            if np.linalg.norm(self._fingertips() - before) < 0.0001:
                break
        return waited

    def _rise(self):
        """If the gripper is down low, go straight up first. Then let the planner
        avoid every object again, except the one in the gripper."""
        if self.target is not None and self.target[2] < LOW:
            low = self.target
            self.move_to(above(low), "up")
            if self.held is not None and self.held.position()[2] < low[2] + 0.05:
                print(f"    {self.held.name} slipped out of the gripper")
                self.held = None
        for obj in [o for o in self.ignored if o is not self.held]:
            self.scenario.set_planning_obstacles_enabled([obj.path], True)
            self.ignored.remove(obj)

    def _ignore(self, obj):
        if obj not in self.ignored:
            self.scenario.set_planning_obstacles_enabled([obj.path], False)
            self.ignored.append(obj)

    def _objects_at(self, point):
        result = []
        for obj in self.objects:
            p = obj.position()
            if np.hypot(p[0] - point[0], p[1] - point[1]) <= NEAR and abs(p[2] - point[2]) <= 0.05:
                result.append(obj)
        return result

    def _move_fingers(self, state):
        """Open or close the fingers; the arm stays where it is."""
        self.gripper = state
        fingers = self.fingers[state]
        if not fingers.reset(self.scenario.read_robot_state(), None, self.t):
            raise RuntimeError("could not read the finger joints")
        started = self.t
        while True:
            if not self.step():
                continue
            self.t += DT
            robot_state = self.scenario.read_robot_state()
            self.scenario.apply_robot_state(fingers.forward(robot_state, None, self.t))
            if self.t - started >= 0.2 and fingers.is_complete(robot_state):
                return
            if self.t - started > GRIPPER_TIMEOUT:
                raise RuntimeError("the fingers did not finish moving")

    def _run(self):
        """Step the simulation until the fingertips reach self.target. Returns the
        remaining hand distance (m). Raises RuntimeError on timeout."""
        controller = self.controllers[self.gripper]
        hand_position = transform_utils.transform_local_to_world(
            self.hand_offset, np.asarray(self.target, dtype=np.float64), self.down,
            dtype=wp.float64, device="cpu",
        ).numpy().reshape(3)
        frame = self.config.tool.controller_frame
        setpoint = mg.RobotState(
            sites=mg.SpatialState.from_name(
                spatial_space=self.scenario.site_space,
                positions=([frame], wp.array([hand_position], dtype=wp.float32, device="cpu")),
                orientations=([frame], wp.array([self.hand_orientation], dtype=wp.float32, device="cpu")),
            )
        )
        if not controller.reset(self.scenario.read_robot_state(), setpoint, self.t):
            raise RuntimeError("the controller could not start")
        started = self.t
        close_since = None
        while True:
            if not self.step():
                continue
            self.t += DT
            self.scenario.sync_world()
            command = controller.forward(self.scenario.read_robot_state(), setpoint, self.t)
            if command is None:
                raise RuntimeError("the controller gave no command")
            self.scenario.apply_robot_state(command)

            positions, orientations = self.scenario.read_tool_pose()
            distance = float(np.linalg.norm(positions[0] - hand_position))
            q = orientations[0] / np.linalg.norm(orientations[0])
            angle = 2.0 * float(np.arccos(min(1.0, abs(float(np.dot(q, self.hand_orientation))))))
            if distance <= POSITION_TOLERANCE and angle <= ANGLE_TOLERANCE:
                close_since = self.t if close_since is None else close_since
                if self.t - close_since >= 0.1:
                    return distance
            else:
                close_since = None
            if self.t - started > MOVE_TIMEOUT:
                raise RuntimeError(f"could not get there: stopped {distance * 1000:.0f} mm away")