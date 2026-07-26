"""Move each NexArm joint in MuJoCo so its motion is easy to inspect."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controllers.nexarm_mujoco_backend import HOME_POSITIONS, JOINT_NAMES, NexArmMujocoBackend


FPS = 50
MOVE_STEPS = 45
HOLD_STEPS = 15
ARM_SWING_RAW = {
    "shoulder_pan": 500.0,
    "shoulder_lift": 350.0,
    "elbow_flex": 400.0,
    "wrist_flex": 450.0,
    "wrist_roll": 700.0,
}


def move(viewer, backend, start, target, label):
    print(label)
    for step in range(1, MOVE_STEPS + 1):
        if not viewer.is_running():
            return False
        phase = step / MOVE_STEPS
        blend = 0.5 - 0.5 * np.cos(np.pi * phase)
        command = start + blend * (target - start)
        action = {f"{name}.pos": float(command[i]) for i, name in enumerate(JOINT_NAMES)}
        backend.step(action)
        viewer.sync()
        time.sleep(1.0 / FPS)
    for _ in range(HOLD_STEPS):
        if not viewer.is_running():
            return False
        backend.step({f"{name}.pos": float(target[i]) for i, name in enumerate(JOINT_NAMES)})
        viewer.sync()
        time.sleep(1.0 / FPS)
    return True


def main() -> None:
    backend = NexArmMujocoBackend(
        model_path=Path("assets/robot_ref/scene.xml"),
        fps=FPS,
        camera_width=160,
        camera_height=160,
        camera_names=("front",),
    )
    backend.reset(settle_steps=200)
    home = np.array([HOME_POSITIONS[name] for name in JOINT_NAMES], dtype=np.float64)
    current = home.copy()

    with mujoco.viewer.launch_passive(backend.model, backend.data) as viewer:
        print("Joint demo started. Close the viewer to stop.")
        for joint_index, joint_name in enumerate(JOINT_NAMES[:-1]):
            amplitude = ARM_SWING_RAW[joint_name]
            for offset, direction in ((amplitude, "+"), (-amplitude, "-"), (0.0, "home")):
                target = home.copy()
                target[joint_index] += offset
                if not move(viewer, backend, current, target, f"{joint_name}: {direction}"):
                    backend.close()
                    return
                current = target

        for gripper_raw, label in ((1195.0, "gripper: close"), (2833.0, "gripper: open")):
            target = home.copy()
            target[-1] = gripper_raw
            if not move(viewer, backend, current, target, label):
                backend.close()
                return
            current = target

        print("Joint demo complete. Close the viewer to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(1.0 / FPS)
    backend.close()


if __name__ == "__main__":
    main()
