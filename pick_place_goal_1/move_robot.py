"""move_robot.py: drive the Franka from the terminal (Isaac Sim 6.2).

You type commands in the terminal and the robot does them:
    move    ->  A1 / A2 / A3 / common_stby / home
    action  ->  grasp / release
    quit

This file only holds the places and the terminal menu. The robot itself
(moving, grasping, releasing) is in ../franka_function_file/function_file.py.

Run:
    ~/isaacsim/python.sh ~/isaacsim_projects/pick_place_goal_1/move_robot.py
"""

import queue
import sys
import threading
from pathlib import Path

# 1. Start Isaac Sim. This must come before any other Isaac Sim import,
#    and function_file imports Isaac Sim modules, so it comes after this.
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": "--headless" in sys.argv})

# 2. Tell Python where the shared robot code is: ../franka_function_file
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "franka_function_file"))

from function_file import FrankaRobot  # noqa: E402

# ---------------------------------------------------------------------------
# Places (metres, robot base at 0,0; +x is in front of the robot, +y to its left)
# ---------------------------------------------------------------------------
CUBE_SIZE = 0.05
GRIP_Z = CUBE_SIZE / 2  # fingertip height for gripping a cube that sits on the ground
PLACES = {
    "A1": (0.40, 0.20, GRIP_Z),
    "A2": (0.40, -0.20, GRIP_Z),
    "A3": (0.55, 0.00, GRIP_Z),
}
COMMON_STBY = (0.35, 0.00, 0.40)  # fingertips here, gripper pointing down
CUBE_STARTS_AT = "A1"

# ---------------------------------------------------------------------------
# Terminal menu. It runs alongside the simulation, so the window stays live
# and the robot holds its position while you type.
# ---------------------------------------------------------------------------
MENU = {
    "move": ("Where to?", ["A1", "A2", "A3", "common_stby", "home"]),
    "action": ("Which?", ["grasp", "release"]),
}


def ask(question, options):
    lookup = {option.lower(): option for option in options}
    while True:
        answer = input(f"{question} ({' / '.join(options)}): ").strip().lower()
        if answer in lookup:
            return lookup[answer]
        print(f"  '{answer}' is not one of the options")


def terminal(commands, finished):
    try:
        while True:
            kind = ask("\nCommand", ["move", "action", "quit"])
            if kind == "quit":
                break
            question, options = MENU[kind]
            finished.clear()
            commands.put(ask(question, options))
            finished.wait()  # don't ask again until the robot is done
    except EOFError:
        pass
    commands.put("quit")


def execute(robot, command):
    if command in PLACES:
        robot.go_to_place(command, PLACES[command])
    elif command == "common_stby":
        robot.go_to("common_stby", COMMON_STBY)
    elif command == "home":
        robot.go_home()
    elif command == "grasp":
        robot.grasp()
    elif command == "release":
        robot.release()


def main():
    robot = FrankaRobot(simulation_app)
    robot.add_cube("Cube", PLACES[CUBE_STARTS_AT], size=CUBE_SIZE)
    for point in PLACES.values():
        robot.add_marker(point)
    robot.start()

    print("\nPlaces (x, y in metres from the robot base; +x in front, +y to the robot's left):")
    for name, (x, y, _) in PLACES.items():
        print(f"  {name}  ({x:.2f}, {y:.2f})" + ("   <- the cube starts here" if name == CUBE_STARTS_AT else ""))
    print(f"  common_stby  fingertips at {COMMON_STBY}, gripper down")
    print("  home  the start pose")
    print("Type in this terminal, not in the Isaac Sim window.")

    commands = queue.Queue()
    finished = threading.Event()
    threading.Thread(target=terminal, args=(commands, finished), daemon=True).start()

    while simulation_app.is_running():
        try:
            command = commands.get_nowait()
        except queue.Empty:
            simulation_app.update()  # nothing to do: the robot holds its position
            continue
        if command == "quit":
            break
        try:
            execute(robot, command)
        except RuntimeError as error:
            print("  FAILED:", error)
        finished.set()


try:
    main()
finally:
    simulation_app.close()