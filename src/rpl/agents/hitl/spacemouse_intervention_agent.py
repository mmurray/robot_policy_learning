import os
import torch
import numpy as np
import threading
import time
from rpl.agents.learned_agent import LearnedAgent
from rpl.utils import pyspacemouse


class FrankaTeleopInterventionAgent(LearnedAgent):
    """
    An agent that combines a learned policy with Franka teleop intervention.
    The learned model runs by default, but can be overridden at any time by
    Space Mouse teleop input. Handles all intervention bookkeeping.
    """

    def __init__(
        self,
        env,
        agent_name="FrankaTeleopInterventionAgent",
        version="1.0",
        model=None,
        device="cuda:0",
        deterministic=False,
        # Teleop parameters
        action_scale=0.02,
        deadzone=0.02,
        enable_gripper=True,
        translation_scale=1.0,
        rotation_scale=1.0,
        action_dim=None,
        invert_x=False,
        invert_y=False,
        reset_delay=1.0,
        # Intervention parameters
        intervention_threshold=0.01,  # Minimum input magnitude to trigger intervention
        reward_intervention=-1.0,
        intervention_rate=1.0,  # All episodes allow intervention by default
        **kwargs,
    ):
        super().__init__(env, agent_name, version, model, device, deterministic, **kwargs)
        
        # Teleop configuration
        self.action_scale = action_scale
        self.deadzone = deadzone
        self.enable_gripper = enable_gripper
        self.translation_scale = translation_scale
        self.rotation_scale = rotation_scale
        self.invert_x = invert_x
        self.invert_y = invert_y
        self.reset_delay = reset_delay
        self.intervention_threshold = intervention_threshold
        self.reward_intervention = reward_intervention
        self.intervention_rate = intervention_rate
        self.batch_size = None
        
        # Determine action dimension
        if action_dim is None:
            self.action_dim = self._determine_action_dim(env)
        else:
            self.action_dim = action_dim
        
        # Teleop state
        self.lock = threading.Lock()
        self.default_action = np.zeros(self.action_dim, dtype=np.float32)
        self.current_teleop_action = self.default_action.copy()
        self.spacemouse_state = None
        self.button_state = [0, 0, 0, 0]
        self.running = True
        
        # Gripper state tracking
        self.gripper_action = 0.0
        self.left_button_pressed = False
        self.right_button_pressed = False
        
        # Reset delay tracking
        self.reset_time = None
        self.in_reset_delay = False
        
        # Intervention state tracking
        self.using_teleop = None
        self.prev_using_teleop = None
        
        # Initialize Space Mouse
        self._init_spacemouse()
        
        print(f"Initialized {self.agent_name} v{self.version}")
        self._print_controls()
        

    def _determine_action_dim(self, env):
        """Determine action dimension from environment."""
        try:
            if hasattr(env, 'action_space') and hasattr(env.action_space, 'shape'):
                action_space_shape = env.action_space.shape
                if len(action_space_shape) == 1:
                    return action_space_shape[0]
                elif len(action_space_shape) == 2:
                    return action_space_shape[1]
                else:
                    return action_space_shape[-1]
            elif hasattr(env, 'single_action_space') and hasattr(env.single_action_space, 'shape'):
                action_space_shape = env.single_action_space.shape
                return action_space_shape[0] if len(action_space_shape) == 1 else action_space_shape[-1]
            else:
                return 7 if self.enable_gripper else 6
        except Exception:
            return 7 if self.enable_gripper else 6

    def _init_spacemouse(self):
        """Initialize Space Mouse connection and start reading thread."""
        try:
            pyspacemouse.open()
        except Exception as e:
            print(f"Failed to open Space Mouse: {e}")
            raise e
        
        # Start Space Mouse reading thread
        self.spacemouse_thread = threading.Thread(target=self._read_spacemouse_loop)
        self.spacemouse_thread.daemon = True
        self.spacemouse_thread.start()

    def _read_spacemouse_loop(self):
        """Continuously read Space Mouse state in a separate thread."""
        while self.running:
            try:
                state = pyspacemouse.read_all()
                if state and len(state) > 0:
                    with self.lock:
                        self._process_spacemouse_state(state)
                time.sleep(0.001)  # Small delay to prevent excessive CPU usage
            except Exception as e:
                print(f"Space Mouse read error: {e}")
                time.sleep(0.01)

    def _process_spacemouse_state(self, state):
        """Process raw Space Mouse state and update current teleop action."""
        # Check if we're in reset delay period
        if self.in_reset_delay:
            current_time = time.time()
            if current_time - self.reset_time < self.reset_delay:
                self.current_teleop_action = self.default_action.copy()
                return
            else:
                self.in_reset_delay = False
        
        if len(state) >= 1:
            device_state = state[0]
            
            # Get 6DOF translation and rotation values (matching SpaceMouseAgent mapping)
            raw_action = np.array([
                -device_state.y,      # x translation
                device_state.x,       # y translation
                device_state.z,       # z translation
                -device_state.roll,   # roll rotation
                -device_state.pitch,  # pitch rotation
                -device_state.yaw     # yaw rotation
            ], dtype=np.float32)
            
            # Apply axis inversions
            if self.invert_x:
                raw_action[0] = -raw_action[0]
                raw_action[3] = -raw_action[3]
            
            if self.invert_y:
                raw_action[1] = -raw_action[1]
                raw_action[4] = -raw_action[4]
            
            # Apply deadzone filtering
            filtered_action = self._apply_deadzone(raw_action)
            
            # Update teleop action
            self._update_teleop_action(filtered_action)
            
            # Update button state
            self.button_state = list(device_state.buttons)
            self._handle_button_press(self.button_state)

    def _apply_deadzone(self, action):
        """Apply deadzone filtering to remove small unwanted movements."""
        filtered_action = np.zeros_like(action)
        for i, val in enumerate(action):
            if abs(val) > self.deadzone:
                sign = 1 if val > 0 else -1
                filtered_action[i] = sign * (abs(val) - self.deadzone) / (1.0 - self.deadzone)
            else:
                filtered_action[i] = 0.0
        return filtered_action

    def _update_teleop_action(self, spacemouse_action):
        """Update the current teleop action based on Space Mouse input."""
        # Scale translation and rotation separately
        scaled_action = spacemouse_action.copy()
        scaled_action[:3] *= self.translation_scale  # Translation
        scaled_action[3:] *= self.rotation_scale     # Rotation
        
        # Apply overall action scale
        scaled_action *= self.action_scale
        
        # Create action vector with correct dimension
        action = np.zeros(self.action_dim, dtype=np.float32)
        
        if self.action_dim == 4:
            # Common format for pick tasks: [x, y, z, gripper]
            action[:3] = scaled_action[:3]
            if self.enable_gripper:
                action[3] = self.gripper_action
        elif self.action_dim == 6:
            # 6DOF without gripper
            action = scaled_action
        elif self.action_dim == 7:
            # Full 6DOF + gripper
            action[:6] = scaled_action
            if self.enable_gripper:
                action[6] = self.gripper_action
        else:
            # For other dimensions, fill what we can
            fill_len = min(self.action_dim, len(scaled_action))
            action[:fill_len] = scaled_action[:fill_len]
            if self.enable_gripper and self.action_dim > 6:
                action[-1] = self.gripper_action
        
        self.current_teleop_action = action

    def _handle_button_press(self, buttons):
        """Handle button press events for gripper control."""
        if not self.enable_gripper or len(buttons) < 2:
            return
        
        # Button 0 (left): Close gripper
        if buttons[0] and not self.left_button_pressed:
            self.gripper_action = -1.0
            self.left_button_pressed = True
        elif not buttons[0] and self.left_button_pressed:
            self.left_button_pressed = False
        
        # Button 1 (right): Open gripper
        if buttons[1] and not self.right_button_pressed:
            self.gripper_action = 1.0
            self.right_button_pressed = True
        elif not buttons[1] and self.right_button_pressed:
            self.right_button_pressed = False
        
        # If no buttons pressed, maintain current gripper position
        if not buttons[0] and not buttons[1]:
            self.gripper_action = 0.0

    def _is_teleop_active(self, teleop_action):
        """Check if teleop input is above intervention threshold."""
        # Check if any component of the teleop action exceeds threshold
        print(teleop_action)
        return np.linalg.norm(teleop_action) > self.intervention_threshold

    def reset(self, observation):
        """Reset agent state at the start of each episode."""
        # Determine batch size from observation
        state = observation['state']
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        
        batch_size = state.shape[0]
        self.batch_size = batch_size
        
        # Initialize intervention tracking
        self.using_teleop = np.zeros((batch_size,), dtype=bool)
        self.prev_using_teleop = np.zeros((batch_size,), dtype=bool)
        
        # Randomly select which elements are allowed to intervene
        # num_allowed = int(np.round(self.intervention_rate * batch_size))
        # mask = np.zeros(batch_size, dtype=bool)
        # mask[:num_allowed] = True
        # np.random.shuffle(mask)
        # self.allow_intervention = mask
        
        # Reset teleop state
        with self.lock:
            self.current_teleop_action = self.default_action.copy()
            
            # Start reset delay if configured
            if self.reset_delay > 0:
                self.reset_time = time.time()
                self.in_reset_delay = True
                print(f"Environment reset - ignoring Space Mouse input for {self.reset_delay}s")

    def act(self, observation, eval_mode=False, **kwargs):
        """Generate action using learned model or teleop intervention."""
        # Get current teleop action
        with self.lock:
            current_teleop = self.current_teleop_action.copy()
        
        batch_size = self.batch_size
        
        # Preprocess observation for learned model
        obs_tensor = self.preprocess_observation(observation)
        
        with torch.no_grad():
            # Always get learned model action
            learned_sample = self.model(obs_tensor, deterministic=self.deterministic or eval_mode, **kwargs)
            learned_actions = self.postprocess_action(learned_sample)
            
            if eval_mode:
                # In eval mode, only use learned model
                action = learned_actions
                interventions = np.zeros((batch_size,), dtype=np.float32)
                takeovers = np.zeros((batch_size,), dtype=np.float32)
                rewards = np.zeros((batch_size,), dtype=np.float32)
            else:
                # Check if teleop is active
                teleop_active = self._is_teleop_active(current_teleop)
                
                # Determine intervention status for each environment in batch
                # For simplicity, apply same teleop signal to all envs in batch
                should_use_teleop = teleop_active
                
                # Update intervention state
                self.prev_using_teleop = self.using_teleop.copy()
                self.using_teleop = np.full((batch_size,), should_use_teleop, dtype=bool)
                
                # Calculate takeovers (transition from learned to teleop)
                takeovers = (~self.prev_using_teleop & self.using_teleop).astype(np.float32)
                
                if teleop_active:
                    # Use teleop action, broadcast to batch dimension
                    teleop_batch = np.tile(current_teleop[None, :], (batch_size, 1))
                    
                    # Mix learned and teleop actions based on intervention mask
                    using_teleop_expanded = self.using_teleop[:, None]
                    action = (teleop_batch * using_teleop_expanded + 
                             learned_actions * (~using_teleop_expanded))
                else:
                    # Use learned action
                    action = learned_actions
                
                # Calculate intervention metrics
                interventions = self.using_teleop.astype(np.float32)
                rewards = np.zeros((batch_size,), dtype=np.float32)
                rewards[takeovers.astype(bool)] = self.reward_intervention

        return {
            'actions': action,
            'interventions': interventions,
            'takeovers': takeovers,
            'rewards': rewards,
        }

    def _print_controls(self):
        """Print the control mappings to the console."""
        print("\nFranka Teleop Intervention Agent Controls:")
        print(f"  Action dimension: {self.action_dim}")
        print("  Mode: Learned model runs by default, teleop can override")
        if self.action_dim == 4:
            print("  Translation: Move the cap to control end-effector position (X, Y, Z)")
            print("  Note: Rotations are disabled for this environment")
        else:
            print("  Translation: Move the cap to control end-effector position (X, Y, Z)")
            print("  Rotation: Twist/tilt the cap to control end-effector orientation")
        
        if self.enable_gripper:
            print("  Left Button: Close gripper")
            print("  Right Button: Open gripper")
        
        print(f"  Intervention threshold: {self.intervention_threshold}")
        print(f"  Translation scale: {self.translation_scale}")
        print(f"  Rotation scale: {self.rotation_scale}")
        print(f"  Overall action scale: {self.action_scale}")
        print(f"  Deadzone: {self.deadzone}")
        print(f"  X-axis inverted: {self.invert_x}")
        print(f"  Y-axis inverted: {self.invert_y}")
        if self.reset_delay > 0:
            print(f"  Reset delay: {self.reset_delay}s")
        print()

    def __del__(self):
        """Clean up resources when the agent is deleted."""
        self.running = False
        if hasattr(self, 'spacemouse_thread') and self.spacemouse_thread.is_alive():
            self.spacemouse_thread.join(timeout=1.0)
        try:
            pyspacemouse.close()
        except:
            pass