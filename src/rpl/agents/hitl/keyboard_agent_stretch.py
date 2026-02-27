import numpy as np
from pynput import keyboard
from rpl.agents.hitl.keyboard_agent import KeyboardAgent

class StretchKeyboardAgent(KeyboardAgent):
    """
    A keyboard teleoperation agent for the simplified StretchEnv with relative control.
    Controls:
    - 'w' / 's': forward/backward base motion
    - 'u' / 'j': lift up/down
    - 'k' / 'h': arm extend/retract
    - 'n' / 'm': gripper open/close
    - 'q': stop all motion
    """

    def __init__(self, env, action_scale=1.0, agent_name="StretchKeyboardAgent", version="2.1"):
        self.action_scale = action_scale

        # 4D action: [wheel_vel, lift_delta, arm_delta, gripper_delta]
        self.key_mappings = {
            'w': (0, +1.0, "Base forward"),
            's': (0, -1.0, "Base backward"),
            'u': (1, +1.0, "Lift up"),
            'j': (1, -1.0, "Lift down"),
            'k': (2, +1.0, "Extend arm"),
            'h': (2, -1.0, "Retract arm"),
            'n': (3, +1.0, "Open gripper"),
            'm': (3, -1.0, "Close gripper"),
            'q': ("stop", 0.0, "Stop all"),
        }

        self._pending_action = np.zeros(4, dtype=np.float32)
        self._was_idle = True
        self._has_received_input = False  # New flag to track first input

        super().__init__(env, agent_name, version, key_mappings=self.key_mappings)

    def _get_default_action(self):
        return np.zeros(4, dtype=np.float32)

    def _update_action(self, key_char):
        if key_char in self.key_mappings:
            self._has_received_input = True  # Mark first input received
            idx, val, _ = self.key_mappings[key_char]
            if idx == "stop":
                self._pending_action = np.zeros(4, dtype=np.float32)
            else:
                self._pending_action[idx] = val * self.action_scale

    def _reset_action(self, key_char):
        # No-op; action is cleared in act()
        pass

    def act(self, observation, eval_mode=False):
        with self.lock:
            action = self._pending_action.copy()
            self._pending_action = np.zeros(4, dtype=np.float32)

            # Idle only if no input has been received yet
            is_idle = not self._has_received_input
            self._was_idle = is_idle

            print(f"idle: {is_idle}")

            return {
                "actions": action[None, :],  # shape (1, 4)
                "idle": np.array([is_idle])  # shape (1,)
            }

    def reset(self, observation=None):
        with self.lock:
            self._pending_action = np.zeros(4, dtype=np.float32)
            self._was_idle = True
            self._has_received_input = False  # Reset input tracking

    def _print_controls(self):
        print("\nSimplified Stretch Robot Keyboard Controls:")
        print("=====================================")
        for key, (_, _, desc) in self.key_mappings.items():
            print(f"  {key.upper()}: {desc}")
        print("=====================================\n")
