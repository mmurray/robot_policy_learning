import numpy as np
import threading
import time
from abc import abstractmethod
from rpl.agents.base_agent import BaseAgent
from rpl.utils import pyspacemouse


class SpaceMouseAgent(BaseAgent):
    """
    A base class for agents controlled by Space Mouse input.
    Extends the BaseAgent class and handles Space Mouse event listening.
    """
    
    def __init__(self, env, agent_name, version, action_scale=1.0, deadzone=0.01, 
                 invert_x=False, invert_y=False, reset_delay=0.5):
        """
        Initialize the SpaceMouseAgent.
        
        Parameters:
            env: The environment to interact with
            agent_name (str): Name of the agent
            version (str): Version of the agent
            action_scale (float): Scaling factor for actions
            deadzone (float): Deadzone threshold for input filtering
            invert_x (bool): Whether to invert X-axis control
            invert_y (bool): Whether to invert Y-axis control
            reset_delay (float): Delay in seconds after reset to allow user to release controls
        """
        super().__init__(env, agent_name, version)
        self.action_scale = action_scale
        self.deadzone = deadzone
        self.invert_x = invert_x
        self.invert_y = invert_y
        self.reset_delay = reset_delay
        self.lock = threading.Lock()
        
        # Set default action (used when no input detected)
        self.default_action = self._get_default_action()
        # Initialize current_action with proper shape and values
        self.current_action = self.default_action.copy()
        
        # Space Mouse state tracking
        self.spacemouse_state = None
        self.button_state = [0, 0, 0, 0]  # Track button states
        self.running = True
        
        # Reset delay tracking
        self.reset_time = None
        self.in_reset_delay = False
        
        # Initialize Space Mouse
        try:
            pyspacemouse.open()
        except Exception as e:
            print(f"Failed to open Space Mouse: {e}")
            raise e
        
        # Start Space Mouse reading thread
        self.spacemouse_thread = threading.Thread(target=self._read_spacemouse_loop)
        self.spacemouse_thread.daemon = True
        self.spacemouse_thread.start()
        
        print(f"Initialized {self.agent_name} v{self.version}")
        if self.reset_delay > 0:
            print(f"Reset delay: {self.reset_delay}s")
        self._print_controls()
    
    def _read_spacemouse_loop(self):
        """
        Continuously read Space Mouse state in a separate thread.
        """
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
        """
        Process raw Space Mouse state and update current action.
        
        Parameters:
            state: Raw state from Space Mouse
        """
        # Check if we're in reset delay period
        if self.in_reset_delay:
            current_time = time.time()
            if current_time - self.reset_time < self.reset_delay:
                # Still in delay period, ignore input and keep default action
                self.current_action = self.default_action.copy()
                return
            else:
                # Delay period is over
                self.in_reset_delay = False
        
        if len(state) >= 1:
            # Extract 6DOF values and buttons from first device
            device_state = state[0]
            
            # Get 6DOF translation and rotation values
            # Note: Coordinate mapping matches SpaceMouseExpert reference
            raw_action = np.array([
                -device_state.y,      # x translation (matches reference: -state[0].y)
                device_state.x,       # y translation (matches reference: state[0].x)
                device_state.z,       # z translation (matches reference: state[0].z)
                -device_state.roll,   # roll rotation (matches reference: -state[0].roll)
                -device_state.pitch,  # pitch rotation (matches reference: -state[0].pitch)
                -device_state.yaw     # yaw rotation (matches reference: -state[0].yaw)
            ], dtype=np.float32)
            
            # Apply axis inversions (X and Y only, leave Z unchanged)
            if self.invert_x:
                raw_action[0] = -raw_action[0]  # Invert X translation
                raw_action[3] = -raw_action[3]  # Invert X rotation (roll)
            
            if self.invert_y:
                raw_action[1] = -raw_action[1]  # Invert Y translation
                raw_action[4] = -raw_action[4]  # Invert Y rotation (pitch)
            
            # Apply deadzone filtering
            filtered_action = self._apply_deadzone(raw_action)
            
            # Update current action through the specific implementation
            self._update_action_from_spacemouse(filtered_action)
            
            # Update button state
            self.button_state = list(device_state.buttons)
            self._handle_button_press(self.button_state)
    
    def _apply_deadzone(self, action):
        """
        Apply deadzone filtering to remove small unwanted movements.
        
        Parameters:
            action (np.array): Raw action from Space Mouse
            
        Returns:
            np.array: Filtered action with deadzone applied
        """
        # Apply deadzone per axis
        filtered_action = np.zeros_like(action)
        for i, val in enumerate(action):
            if abs(val) > self.deadzone:
                # Scale to maintain full range after deadzone
                sign = 1 if val > 0 else -1
                filtered_action[i] = sign * (abs(val) - self.deadzone) / (1.0 - self.deadzone)
            else:
                filtered_action[i] = 0.0
        
        return filtered_action
    
    @abstractmethod
    def _get_default_action(self):
        """
        Get the default action when no input is detected.
        
        Returns:
            The default action
        """
        pass
    
    @abstractmethod
    def _update_action_from_spacemouse(self, spacemouse_action):
        """
        Update the current action based on Space Mouse input.
        
        Parameters:
            spacemouse_action (np.array): 6DOF action from Space Mouse [x,y,z,roll,pitch,yaw]
        """
        pass
    
    def _handle_button_press(self, buttons):
        """
        Handle button press events. Override in subclass for custom button behavior.
        
        Parameters:
            buttons (list): Current button states
        """
        pass
    
    def _print_controls(self):
        """
        Print the control mappings to the console.
        """
        print("\nSpace Mouse Controls:")
        print("  Translation: Move the cap to translate in X, Y, Z")
        print("  Rotation: Twist/tilt the cap to rotate around X, Y, Z axes")
        print("  Buttons: Use device buttons for additional functionality")
        print(f"  Action scale: {self.action_scale}")
        print(f"  Deadzone: {self.deadzone}")
        print(f"  X-axis inverted: {self.invert_x}")
        print(f"  Y-axis inverted: {self.invert_y}")
        if self.reset_delay > 0:
            print(f"  Reset delay: {self.reset_delay}s (time to release controls after task completion)")
        print()
    
    def act(self, observation, eval_mode=False):
        """
        Return the current action based on Space Mouse state.
        This method implements the abstract method from BaseAgent.
        
        Parameters:
            observation: The current observation from the environment
            eval_mode (bool): Whether to run in evaluation mode
        
        Returns:
            dict: The current action including actions key with correct shape
        """
        with self.lock:
            # Create a copy of the current action to avoid threading issues
            action = self.current_action.copy() if self.current_action is not None else self.default_action.copy()
            
            # Ensure action has the correct shape
            if action.ndim == 0:
                # Handle scalar case - this shouldn't happen
                action = np.array([action])
            elif action.ndim > 1:
                # Flatten if somehow multi-dimensional
                action = action.flatten()
            
            # Return the action dictionary - match the keyboard agent format
            return {'actions': np.array([action])}
    
    def reset(self, observation=None):
        """
        Reset the agent's state when the environment is reset.
        Includes optional delay to allow user to release Space Mouse controls.
        
        Parameters:
            observation: The initial observation from the reset environment
        """
        with self.lock:
            self.current_action = self.default_action.copy()
            
            # Start reset delay if configured
            if self.reset_delay > 0:
                self.reset_time = time.time()
                self.in_reset_delay = True
                print(f"Environment reset - ignoring Space Mouse input for {self.reset_delay}s to allow control release")
    
    def __del__(self):
        """
        Clean up resources when the agent is deleted.
        """
        self.running = False
        if hasattr(self, 'spacemouse_thread') and self.spacemouse_thread.is_alive():
            self.spacemouse_thread.join(timeout=1.0)
        try:
            pyspacemouse.close()
        except:
            pass


class FrankaSpaceMouseAgent(SpaceMouseAgent):
    """
    A Space Mouse agent specialized for controlling a Franka robot arm.
    Maps 6DOF Space Mouse input to robot end-effector control.
    """
    
    def __init__(self, env, agent_name="FrankaSpaceMouseAgent", version="1.0", 
                 action_scale=0.02, deadzone=0.02, enable_gripper=True, 
                 translation_scale=1.0, rotation_scale=1.0, action_dim=None,
                 invert_x=False, invert_y=False, reset_delay=1.0):
        """
        Initialize the FrankaSpaceMouseAgent.
        
        Parameters:
            env: The environment to interact with
            agent_name (str): Name of the agent
            version (str): Version of the agent
            action_scale (float): Overall scaling factor for actions
            deadzone (float): Deadzone threshold for input filtering
            enable_gripper (bool): Whether to enable gripper control via buttons
            translation_scale (float): Additional scaling for translation movements
            rotation_scale (float): Additional scaling for rotation movements
            action_dim (int): Override action dimension (auto-detect from env if None)
            invert_x (bool): Whether to invert X-axis control
            invert_y (bool): Whether to invert Y-axis control
            reset_delay (float): Delay in seconds after reset to allow user to release controls
        """
        self.enable_gripper = enable_gripper
        self.translation_scale = translation_scale
        self.rotation_scale = rotation_scale
        
        # Determine action dimension from environment if not specified
        if action_dim is None:
            try:
                # Try to get action space from environment
                if hasattr(env, 'action_space') and hasattr(env.action_space, 'shape'):
                    action_space_shape = env.action_space.shape
                    
                    # Handle different action space shapes
                    if len(action_space_shape) == 1:
                        # Simple 1D action space: (4,)
                        self.action_dim = action_space_shape[0]
                    elif len(action_space_shape) == 2:
                        # 2D action space: (1, 4) - take the second dimension
                        self.action_dim = action_space_shape[1]
                    else:
                        # Fallback for other shapes
                        self.action_dim = action_space_shape[-1]
                        
                elif hasattr(env, 'single_action_space') and hasattr(env.single_action_space, 'shape'):
                    action_space_shape = env.single_action_space.shape
                    self.action_dim = action_space_shape[0] if len(action_space_shape) == 1 else action_space_shape[-1]
                else:
                    # Default fallback
                    self.action_dim = 7 if enable_gripper else 6
            except Exception as e:
                self.action_dim = 7 if enable_gripper else 6
        else:
            self.action_dim = action_dim
        
        # Gripper state tracking
        self.gripper_action = 0.0
        self.left_button_pressed = False
        self.right_button_pressed = False
        
        # Call parent constructor
        super().__init__(env, agent_name, version, action_scale, deadzone, invert_x, invert_y, reset_delay)
    
    def _get_default_action(self):
        """
        Get the default action when no input is detected.
        
        Returns:
            np.array: The default action (zeros with correct dimension)
        """
        return np.zeros(self.action_dim, dtype=np.float32)
    
    def _update_action_from_spacemouse(self, spacemouse_action):
        """
        Update the current action based on Space Mouse input.
        
        Parameters:
            spacemouse_action (np.array): 6DOF action from Space Mouse [x,y,z,roll,pitch,yaw]
        """
        # Scale translation and rotation separately
        scaled_action = spacemouse_action.copy()
        scaled_action[:3] *= self.translation_scale  # Translation (x, y, z)
        scaled_action[3:] *= self.rotation_scale     # Rotation (roll, pitch, yaw)
        
        # Apply overall action scale
        scaled_action *= self.action_scale
        
        # Create action vector with correct dimension
        action = np.zeros(self.action_dim, dtype=np.float32)
        
        if self.action_dim == 4:
            # Common format for pick tasks: [x, y, z, gripper]
            action[:3] = scaled_action[:3]  # Translation only
            if self.enable_gripper:
                action[3] = self.gripper_action
        elif self.action_dim == 6:
            # 6DOF without gripper: [x, y, z, roll, pitch, yaw]
            action = scaled_action
        elif self.action_dim == 7:
            # Full 6DOF + gripper: [x, y, z, roll, pitch, yaw, gripper]
            action[:6] = scaled_action
            if self.enable_gripper:
                action[6] = self.gripper_action
        else:
            # For other dimensions, fill what we can
            fill_len = min(self.action_dim, len(scaled_action))
            action[:fill_len] = scaled_action[:fill_len]
            
            # Add gripper action at the end if enabled and there's space
            if self.enable_gripper and self.action_dim > 6:
                action[-1] = self.gripper_action
        
        self.current_action = action
    
    def _handle_button_press(self, buttons):
        """
        Handle button press events for gripper control.
        
        Parameters:
            buttons (list): Current button states
        """
        if not self.enable_gripper or len(buttons) < 2:
            return
        
        # Button 0 (left): Close gripper
        if buttons[0] and not self.left_button_pressed:
            self.gripper_action = -1.0  # Close gripper
            self.left_button_pressed = True
        elif not buttons[0] and self.left_button_pressed:
            self.left_button_pressed = False
        
        # Button 1 (right): Open gripper  
        if buttons[1] and not self.right_button_pressed:
            self.gripper_action = 1.0   # Open gripper
            self.right_button_pressed = True
        elif not buttons[1] and self.right_button_pressed:
            self.right_button_pressed = False
        
        # If no buttons pressed, maintain current gripper position
        if not buttons[0] and not buttons[1]:
            self.gripper_action = 0.0
    
    def _print_controls(self):
        """
        Print the control mappings to the console.
        """
        print("\nFranka Space Mouse Controls:")
        print(f"  Action dimension: {self.action_dim}")
        if self.action_dim == 4:
            print("  Translation: Move the cap to control end-effector position (X, Y, Z)")
            print("  Note: Rotations are disabled for this environment")
        else:
            print("  Translation: Move the cap to control end-effector position (X, Y, Z)")
            print("  Rotation: Twist/tilt the cap to control end-effector orientation (Roll, Pitch, Yaw)")
        
        if self.enable_gripper:
            print("  Left Button: Close gripper")
            print("  Right Button: Open gripper")
        print(f"  Translation scale: {self.translation_scale}")
        print(f"  Rotation scale: {self.rotation_scale}")
        print(f"  Overall action scale: {self.action_scale}")
        print(f"  Deadzone: {self.deadzone}")
        print(f"  X-axis inverted: {self.invert_x}")
        print(f"  Y-axis inverted: {self.invert_y}")
        if self.reset_delay > 0:
            print(f"  Reset delay: {self.reset_delay}s (time to release controls after task completion)")
        print()


class PointMazeSpaceMouseAgent(SpaceMouseAgent):
    """
    A Space Mouse agent specialized for controlling a point in a 2D maze.
    Uses only X-Y translation from the Space Mouse for movement.
    """
    
    def __init__(self, env, agent_name="PointMazeSpaceMouseAgent", version="1.0", 
                 action_scale=0.25, deadzone=0.05, invert_x=False, invert_y=False, reset_delay=0.5):
        """
        Initialize the PointMazeSpaceMouseAgent.
        
        Parameters:
            env: The environment to interact with
            agent_name (str): Name of the agent
            version (str): Version of the agent  
            action_scale (float): Scaling factor for actions
            deadzone (float): Deadzone threshold for input filtering
            invert_x (bool): Whether to invert X-axis control
            invert_y (bool): Whether to invert Y-axis control
            reset_delay (float): Delay in seconds after reset to allow user to release controls
        """
        # Call parent constructor
        super().__init__(env, agent_name, version, action_scale, deadzone, invert_x, invert_y, reset_delay)
    
    def _get_default_action(self):
        """
        Get the default action when no input is detected.
        
        Returns:
            np.array: The default action (zeros for 2D movement)
        """
        # For point maze: [x, y]
        return np.zeros(2, dtype=np.float32)
    
    def _update_action_from_spacemouse(self, spacemouse_action):
        """
        Update the current action based on Space Mouse input.
        Only uses X and Y translation for 2D maze navigation.
        
        Parameters:
            spacemouse_action (np.array): 6DOF action from Space Mouse [x,y,z,roll,pitch,yaw]
        """
        # Extract only X and Y translation for 2D movement
        movement_2d = spacemouse_action[:2]  # [x, y]
        
        # Normalize if non-zero to ensure consistent speed in all directions
        norm = np.linalg.norm(movement_2d)
        if norm > 0:
            movement_2d = movement_2d / norm
        
        # Apply action scale
        self.current_action = movement_2d * self.action_scale
    
    def _print_controls(self):
        """
        Print the control mappings to the console.
        """
        print("\nPoint Maze Space Mouse Controls:")
        print("  Translation X-Y: Move the cap horizontally to navigate the maze")
        print("  Note: Z translation and all rotations are ignored")
        print(f"  Action scale: {self.action_scale}")
        print(f"  Deadzone: {self.deadzone}")
        print(f"  X-axis inverted: {self.invert_x}")
        print(f"  Y-axis inverted: {self.invert_y}")
        if self.reset_delay > 0:
            print(f"  Reset delay: {self.reset_delay}s (time to release controls after task completion)")
        print()