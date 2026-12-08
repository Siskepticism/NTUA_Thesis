"""Interactive MuJoCo sim-to-sim evaluation for Unitree H1_2 (12-DOF leg policy).

Matches Isaac Lab training config (env.yaml):
  - Physics: 200 Hz (dt=0.005 s), Policy: 50 Hz (decimation=4)
  - Policy obs (240 = 48 x 5, history_order='term', oldest-first):
      base_lin_vel(3), base_ang_vel(3), projected_gravity(3),
      velocity_commands(3), joint_pos_rel(12), joint_vel_rel(12), last_action(12)
  - Policy actions (12 leg joints, scale=0.25, offset=default_pos)
  - Upper body held at 0.0 rad with training PD gains (kp=100, kd=5)
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np


# ---------------------------------------------------------------------------
# Exact training parameters from env.yaml
# ---------------------------------------------------------------------------
SIM_DT = 0.002
DECIMATION = 10
ACTION_SCALE = 0.25
HISTORY_LENGTH = 5
SPAWN_HEIGHT = 1.05

# Velocity command limits from env.yaml
CMD_LIMITS = {
    "vx": (-0.5, 1.0),
    "vy": (-0.5, 0.5),
    "vyaw": (-1.0, 1.0),
}

# Candidate Isaac Lab 12-leg-joint orderings (preserve_order=False in env.yaml)
LEG_JOINTS_BFS = [
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]

LEG_JOINTS_DFS = [
    "left_hip_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_yaw_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

DEFAULT_JOINT_POS = {
    "left_hip_pitch_joint": -0.16,
    "right_hip_pitch_joint": -0.16,
    "left_knee_joint": 0.36,
    "right_knee_joint": 0.36,
    "left_ankle_pitch_joint": -0.20,
    "right_ankle_pitch_joint": -0.20,
}

def get_actuator_params(joint_name: str) -> tuple[float, float, float]:
    """Return (kp, kd, effort_limit) matching env.yaml actuators."""
    if "hip_" in joint_name:
        return 200.0, 2.5, 220.0
    if "knee_joint" in joint_name:
        return 300.0, 4.0, 360.0
    if "ankle_pitch_joint" in joint_name:
        return 40.0, 2.0, 60.0
    if "ankle_roll_joint" in joint_name:
        return 40.0, 2.0, 40.0
    # Upper body (torso, shoulder, elbow, wrist)
    return 100.0, 5.0, 100.0

# ---------------------------------------------------------------------------
# Policy loader (supports self-contained policy.pt OR complete policy.onnx)
# ---------------------------------------------------------------------------
class PolicyRunner:
    def __init__(self, path: Path):
        self.path = path
        self.is_onnx = path.suffix.lower() == ".onnx"
        if self.is_onnx:
            import onnxruntime as ort

            self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

            #self.obs = self.sess.get_inputs()[0]
            #self.h_in_onnx_metadata = self.sess.get_inputs()[1]
            #self.c_in_onnx_metadata = self.sess.get_inputs()[2]

            self.h_in_actual = np.zeros((1,1,256), dtype=np.float32)
            self.c_in_actual = np.zeros((1,1,256), dtype=np.float32)

            #self.input_name = self.sess.get_inputs()[0].name
            self.obs_dim = self.sess.get_inputs()[0].shape[-1]
            print(f"[Policy] Loaded ONNX: {path.name} (obs_dim={self.obs_dim})")
        else:
            import torch

            self.torch = torch
            self.model = torch.jit.load(str(path), map_location="cpu")
            self.model.eval()
            print(f"[Policy] Loaded TorchScript: {path.name}")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        obs_2d = obs.astype(np.float32, copy=False)[None, :]
        if self.is_onnx:

            
            inputs = {
                "obs": obs_2d,
                "h_in":self.h_in_actual,
                "c_in":self.c_in_actual
            }

            actions, h_out, c_out = self.sess.run(None,inputs)

            self.h_in_actual = h_out
            self.c_in_actual = c_out

            return actions[0]
            #return self.sess.run(None, {self.input_name: obs_2d})[0][0]
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(obs_2d)).numpy()[0]



    def reset(self):

        if self.is_onnx:    
            self.h_in_actual.fill(0.0)
            self.c_in_actual.fill(0.0)
        else:
            if hasattr(self.model, "reset"):
                self.model.reset()
            else:
                self.model.hidden_state.zero_()
                self.model.cell_state.zero_()

# ---------------------------------------------------------------------------
# Gamepad + Keyboard command controller
# ---------------------------------------------------------------------------

class CommandController:
    def __init__(self, deadzone: float = 0.08, smoothing: float = 0.25):
        self.cmd = np.zeros(3, dtype=np.float32)  # [vx, vy, vyaw]
        self.deadzone = deadzone
        self.smoothing = smoothing
        self.reset_requested = False
        self.push_requested = False
        self._prev_buttons: dict[int, bool] = {}

        self.joystick = None
        try:
            import pygame

            self.pygame = pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() > 0:
                self.joystick = pygame.joystick.Joystick(0)
                self.joystick.init()
                print(f"[Gamepad] Connected: {self.joystick.get_name()}")
            else:
                print("[Gamepad] None detected — using keyboard controls inside MuJoCo window.")
        except Exception as exc:
            self.pygame = None
            print(f"[Gamepad] Disabled ({exc}) — using keyboard controls.")

    def _apply_deadzone(self, value: float) -> float:
        if abs(value) < self.deadzone:
            return 0.0
        return float(np.sign(value) * (abs(value) - self.deadzone) / (1.0 - self.deadzone))

    def _pressed_edge(self, btn_idx: int) -> bool:
        if self.joystick is None or btn_idx >= self.joystick.get_numbuttons():
            return False
        curr = bool(self.joystick.get_button(btn_idx))
        prev = self._prev_buttons.get(btn_idx, False)
        self._prev_buttons[btn_idx] = curr
        return curr and not prev

    def poll_gamepad(self):
        if self.joystick is None or self.pygame is None:
            return
        self.pygame.event.pump()

        # Axis 0: Left X (+right), Axis 1: Left Y (+down)
        lx = self._apply_deadzone(self.joystick.get_axis(0))
        ly = self._apply_deadzone(-self.joystick.get_axis(1))  # invert so push-up = forward

        # Right Stick X is axis 2 on Xbox (XInput) and PS4/PS5 (SDL2 HIDAPI) on Windows
        name = self.joystick.get_name().lower()
        if any(k in name for k in ("xbox", "xinput", "ps4", "ps5", "dualshock", "dualsense", "wireless controller")):
            rx_axis = 2
        else:
            rx_axis = 2 if self.joystick.get_numaxes() <= 3 else 3
        rx = self._apply_deadzone(self.joystick.get_axis(rx_axis))

        target_vx = ly * CMD_LIMITS["vx"][1] if ly >= 0 else ly * abs(CMD_LIMITS["vx"][0])
        target_vy = -lx * CMD_LIMITS["vy"][1]      # robot +Y is left
        target_vyaw = -rx * CMD_LIMITS["vyaw"][1]  # robot +Z yaw is counter-clockwise (left)

        target = np.array([target_vx, target_vy, target_vyaw], dtype=np.float32)
        self.cmd = (1.0 - self.smoothing) * self.cmd + self.smoothing * target

        if self._pressed_edge(0):  # A / Cross -> stop
            self.cmd[:] = 0.0
        if self._pressed_edge(1):  # B / Circle -> reset robot
            self.reset_requested = True
        if any([self._pressed_edge(b) for b in (4, 5, 9, 10)]):  # Xbox LB/RB or PS4 L1/R1 -> push
            self.push_requested = True

    def on_key(self, keycode: int):
        """MuJoCo viewer keyboard callback (focus the MuJoCo window)."""
        if not (0 <= keycode < 128):
            return
        ch = chr(keycode).upper()
        if ch == "I":
            self.cmd[0] = np.clip(self.cmd[0] + 0.15, *CMD_LIMITS["vx"])
        elif ch == "K":
            self.cmd[0] = np.clip(self.cmd[0] - 0.15, *CMD_LIMITS["vx"])
        elif ch == "J":
            self.cmd[1] = np.clip(self.cmd[1] + 0.15, *CMD_LIMITS["vy"])
        elif ch == "L":
            self.cmd[1] = np.clip(self.cmd[1] - 0.15, *CMD_LIMITS["vy"])
        elif ch == "U":
            self.cmd[2] = np.clip(self.cmd[2] + 0.20, *CMD_LIMITS["vyaw"])
        elif ch == "O":
            self.cmd[2] = np.clip(self.cmd[2] - 0.20, *CMD_LIMITS["vyaw"])
        elif ch == "X":
            self.cmd[:] = 0.0
        elif ch == "R":
            self.reset_requested = True
        elif ch == "P":
            self.push_requested = True

# ---------------------------------------------------------------------------
# Per-term history buffer matching Isaac Lab ObservationManager
# ---------------------------------------------------------------------------
class TermHistoryBuffer:
    """Stacks each observation term oldest-first across `history_length` steps."""

    def __init__(self, term_dims: list[int], history_length: int):
        self.history_length = history_length
        self.buffers = [deque(maxlen=history_length) for _ in term_dims]

    def reset(self, terms: list[np.ndarray]):
        for buf, val in zip(self.buffers, terms, strict=True):
            buf.clear()
            for _ in range(self.history_length):
                buf.append(val.astype(np.float32).copy())

    def append_and_flatten(self, terms: list[np.ndarray]) -> np.ndarray:
        chunks = []
        for buf, val in zip(self.buffers, terms, strict=True):
            buf.append(val.astype(np.float32).copy())
            chunks.append(np.concatenate(list(buf), axis=0))
        return np.concatenate(chunks, axis=0)


# ---------------------------------------------------------------------------
# Main simulation setup & loop
# ---------------------------------------------------------------------------
def build_joint_tables(model: mujoco.MjModel, leg_joint_names: list[str]):
    """Map every actuated joint by name and configure pure torque mode + armature=0.01."""
    jnt_to_act: dict[int, int] = {}
    for act_id in range(model.nu):
        jnt_id = int(model.actuator_trnid[act_id, 0])
        jnt_to_act[jnt_id] = act_id

    all_joints = []
    for jnt_id in range(model.njnt):
        if model.jnt_type[jnt_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
        if jnt_id not in jnt_to_act:
            continue
        act_id = jnt_to_act[jnt_id]
        kp, kd, effort = get_actuator_params(name)
        qpos_adr = int(model.jnt_qposadr[jnt_id])
        dof_adr = int(model.jnt_dofadr[jnt_id])
        q_default = DEFAULT_JOINT_POS.get(name, 0.0)

        # Match env.yaml: explicit torque control + armature=0.01 (no double passive damping)
        model.dof_armature[dof_adr] = 0.01
        model.dof_damping[dof_adr] = 0.0
        model.actuator_dyntype[act_id] = mujoco.mjtDyn.mjDYN_NONE
        model.actuator_gaintype[act_id] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[act_id] = mujoco.mjtBias.mjBIAS_NONE
        model.actuator_gainprm[act_id, :] = 0.0
        model.actuator_gainprm[act_id, 0] = 1.0
        model.actuator_biasprm[act_id, :] = 0.0
        model.actuator_ctrllimited[act_id] = 1
        model.actuator_ctrlrange[act_id] = [-effort, effort]

        all_joints.append(
            {
                "name": name,
                "act_id": act_id,
                "qpos_adr": qpos_adr,
                "dof_adr": dof_adr,
                "kp": kp,
                "kd": kd,
                "effort": effort,
                "q_default": q_default,
            }
        )

    by_name = {j["name"]: j for j in all_joints}
    missing = [n for n in leg_joint_names if n not in by_name]
    if missing:
        raise ValueError(f"Leg joints missing from XML: {missing}\nAvailable: {list(by_name)}")

    leg_joints = [by_name[n] for n in leg_joint_names]
    print(f"[Model] Mapped {len(all_joints)} actuated joints ({len(leg_joints)} policy legs, "
          f"{len(all_joints) - len(leg_joints)} held upper-body).")
    for i, j in enumerate(leg_joints):
        print(f"  policy[{i:2d}] -> {j['name']:24s} (act={j['act_id']:2d}, q0={j['q_default']:+.2f}, "
              f"kp={j['kp']:.0f}, kd={j['kd']:.1f})")
    return all_joints, leg_joints


def reset_robot(model: mujoco.MjModel, data: mujoco.MjData, all_joints: list[dict]):
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, SPAWN_HEIGHT]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # MuJoCo identity quaternion [w, x, y, z]
    for j in all_joints:
        data.qpos[j["qpos_adr"]] = j["q_default"]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    


def compute_obs_terms(
    data: mujoco.MjData,
    leg_joints: list[dict],
    cmd: np.ndarray,
    last_action: np.ndarray,
) -> list[np.ndarray]:
    quat = data.qpos[3:7]  # [w, x, y, z]
    rot_mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot_mat, quat)
    R = rot_mat.reshape(3, 3)  # world_from_body

    #base_lin_vel = (R.T @ data.qvel[0:3]).astype(np.float32)  # pelvis local frame
    base_ang_vel = data.qvel[3:6].astype(np.float32)          # already local frame for freejoint
    proj_gravity = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)

    q_leg = np.array([data.qpos[j["qpos_adr"]] - j["q_default"] for j in leg_joints], dtype=np.float32)
    dq_leg = np.array([data.qvel[j["dof_adr"]] for j in leg_joints], dtype=np.float32)

    return [base_ang_vel, proj_gravity, cmd.copy(), q_leg, dq_leg, last_action.copy()]#drop base_lin_vel for student network


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--xml",
        type=Path,
        default=Path("assets/h1_2/scene_obstacles.xml"),
        help="Path to MuJoCo scene XML.",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("checkpoints/h1_2_rough_student/policy.pt"),
        help="Path to exported policy.pt (TorchScript) or policy.onnx.",
    )
    parser.add_argument(
        "--joint-order",
        choices=["bfs", "dfs"],
        default="bfs",
        help="Isaac Lab 12-leg joint order (try dfs if robot immediately tangles legs).",
    )
    parser.add_argument("--stand-only", action="store_true", help="Zero policy actions to test PD standing.")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    model.opt.timestep = SIM_DT
    data = mujoco.MjData(model)

    leg_names = LEG_JOINTS_BFS if args.joint_order == "bfs" else LEG_JOINTS_DFS
    all_joints, leg_joints = build_joint_tables(model, leg_names)
    policy = PolicyRunner(args.policy)
    controller = CommandController()

    reset_robot(model, data, all_joints)
    last_action = np.zeros(len(leg_joints), dtype=np.float32)
    targets = {j["name"]: j["q_default"] for j in all_joints}

    history = TermHistoryBuffer([3, 3, 3, 12, 12, 12], HISTORY_LENGTH) #for the student we have 6 terms, we take base_lin_vel out(x3)
    history.reset(compute_obs_terms(data, leg_joints, controller.cmd, last_action))

    policy.reset()

    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    print("\nControls (focus MuJoCo window for keyboard):")
    print("  Gamepad : Left Stick = Move (vx/vy) | Right Stick X = Turn | A = Stop | B = Reset | LB/RB = Push")
    print("  Keyboard: I/K = Fwd/Back | J/L = Strafe | U/O = Turn | X = Stop | R = Reset | P = Push\n")

    step_count = 0
    last_print = time.perf_counter()

    with mujoco.viewer.launch_passive(model, data, key_callback=controller.on_key) as viewer:
        # Smooth camera following the pelvis
        if pelvis_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = pelvis_id
            viewer.cam.distance = 3.2
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -18.0

        while viewer.is_running():
            loop_start = time.perf_counter()

            # 1. Policy step (50 Hz)
            if step_count % DECIMATION == 0:
                controller.poll_gamepad()

                if controller.reset_requested:
                    reset_robot(model, data, all_joints)
                    last_action[:] = 0.0
                    targets = {j["name"]: j["q_default"] for j in all_joints}
                    history.reset(compute_obs_terms(data, leg_joints, controller.cmd, last_action))
                    controller.reset_requested = False
                    policy.reset()

                if controller.push_requested:
                    # Synthetic 0.8 m/s lateral velocity shove (matches push_robot training event)
                    data.qvel[1] += np.random.choice([-0.8, 0.8])
                    controller.push_requested = False

                terms = compute_obs_terms(data, leg_joints, controller.cmd, last_action)
                obs = history.append_and_flatten(terms)

                if args.stand_only:
                    action = np.zeros_like(last_action)
                else:
                    action = policy(obs)

                last_action = action.astype(np.float32)
                for j, a in zip(leg_joints, last_action):
                    targets[j["name"]] = j["q_default"] + float(a) * ACTION_SCALE

            # 2. Physics + 200 Hz PD torque loop
            for j in all_joints:
                q = data.qpos[j["qpos_adr"]]
                dq = data.qvel[j["dof_adr"]]
                tau = j["kp"] * (targets[j["name"]] - q) - j["kd"] * dq
                data.ctrl[j["act_id"]] = np.clip(tau, -j["effort"], j["effort"])

            mujoco.mj_step(model, data)
            step_count += 1

            # Sync viewer at 50 Hz
            if step_count % DECIMATION == 0:
                viewer.sync()

            # Print live command + actual speed every 0.5 s
            now = time.perf_counter()
            if now - last_print > 0.5:
                v_actual = np.linalg.norm(data.qvel[0:2])
                print(
                    f"\rcmd=[vx:{controller.cmd[0]:+.2f}, vy:{controller.cmd[1]:+.2f}, "
                    f"wz:{controller.cmd[2]:+.2f}] | speed={v_actual:.2f} m/s | z={data.qpos[2]:.2f} m",
                    end="",
                    flush=True,
                )
                last_print = now

            # Real-time pacing
            elapsed = time.perf_counter() - loop_start
            if elapsed < SIM_DT:
                time.sleep(SIM_DT - elapsed)


if __name__ == "__main__":
    main()