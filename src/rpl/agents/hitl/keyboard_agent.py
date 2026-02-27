import numpy as np
import threading
import time
from abc import abstractmethod
from pynput import keyboard
from rpl.agents.base_agent import BaseAgent

class KeyboardAgent(BaseAgent):
    """
    A base class for agents controlled by keyboard input.
    Extends the BaseAgent class and handles keyboard event listening.
    """
    
    def __init__(self, env, agent_name, version, key_mappings=None):
        """
        Initialize the KeyboardAgent.
        
        Parameters:
            env: The environment to interact with
            agent_name (str): Name of the agent
            version (str): Version of the agent
            key_mappings (dict, optional): Mapping of keys to actions
        """
        super().__init__(env, agent_name, version)
        self.key_mappings = key_mappings if key_mappings is not None else {}
        self.lock = threading.Lock()
        
        # Set default action (used when no key is pressed)
        self.default_action = self._get_default_action()
        # Initialize current_action with proper shape and values - BEFORE starting the keyboard listener
        self.current_action = self.default_action.copy()
        
        # Initialize keyboard listener
        self.keyboard_listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release
        )
        self.keyboard_listener.start()
        
        print(f"Initialized {self.agent_name} v{self.version}")
        self._print_controls()
    
    def _on_press(self, key):
        """
        Handle key press events.
        
        Parameters:
            key: The key that was pressed
        """
        try:
            # Try to get the character from the key
            key_char = key.char
        except AttributeError:
            # If the key doesn't have a char attribute (e.g., special keys)
            key_char = str(key)
        
        # Update action if the key is mapped
        if key_char in self.key_mappings:
            with self.lock:
                self._update_action(key_char)
    
    def _on_release(self, key):
        """
        Handle key release events.
        
        Parameters:
            key: The key that was released
        """
        try:
            key_char = key.char
        except AttributeError:
            key_char = str(key)
        
        # Reset action to default if the key is mapped
        if key_char in self.key_mappings:
            with self.lock:
                self._reset_action(key_char)
    
    @abstractmethod
    def _get_default_action(self):
        """
        Get the default action when no key is pressed.
        
        Returns:
            dict: The default action
        """
        pass
    
    @abstractmethod
    def _update_action(self, key_char):
        """
        Update the current action based on a key press.
        
        Parameters:
            key_char (str): The character of the key that was pressed
        """
        pass
    
    @abstractmethod
    def _reset_action(self, key_char):
        """
        Reset the action component associated with a released key.
        
        Parameters:
            key_char (str): The character of the key that was released
        """
        pass
    
    def _print_controls(self):
        """
        Print the control mappings to the console.
        """
        print("\nKeyboard Controls:")
        for key, action_description in self.key_mappings.items():
            if isinstance(action_description, dict) and 'description' in action_description:
                print(f"  {key}: {action_description['description']}")
            else:
                print(f"  {key}: {action_description}")
        print()
    
    def act(self, observation, eval_mode=False):
        """
        Return the current action based on keyboard state.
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
            
            # For point maze, ensure action is always a 2D array with correct shape
            if not isinstance(action, np.ndarray) or action.shape != (2,):
                print(f"WARNING: Invalid action shape detected: {action.shape if isinstance(action, np.ndarray) else type(action)}")
                # Fallback to zero action with correct shape
                action = np.zeros(2, dtype=np.float32)
            
            # Return the action dictionary
            return {'actions': np.array([action])}
    
    def reset(self, observation=None):
        """
        Reset the agent's state when the environment is reset.
        
        Parameters:
            observation: The initial observation from the reset environment
        """
        with self.lock:
            self.current_action = self.default_action.copy()
    
    def __del__(self):
        """
        Clean up resources when the agent is deleted.
        """
        if hasattr(self, 'keyboard_listener') and self.keyboard_listener.is_alive():
            self.keyboard_listener.stop()


class PointMazeKeyboardAgent(KeyboardAgent):
    """
    A keyboard agent specialized for controlling a point in a 2D maze.
    Uses WASD or arrow keys for movement.
    """
    
    def __init__(self, env, agent_name="PointMazeKeyboardAgent", version="1.0", action_scale=0.25):
        """
        Initialize the PointMazeKeyboardAgent.
        
        Parameters:
            env: The environment to interact with
            agent_name (str): Name of the agent
            version (str): Version of the agent
            action_scale (float): Scaling factor for actions
        """
        self.action_scale = action_scale
        
        # Define key mappings with descriptions for better user information
        key_mappings = {
            'w': {'action': np.array([0.0, 1.0], dtype=np.float32), 'description': 'Move up'},
            'a': {'action': np.array([-1.0, 0.0], dtype=np.float32), 'description': 'Move left'},
            's': {'action': np.array([0.0, -1.0], dtype=np.float32), 'description': 'Move down'},
            'd': {'action': np.array([1.0, 0.0], dtype=np.float32), 'description': 'Move right'},
            # Alternative arrow key controls
            'Key.up': {'action': np.array([0.0, 1.0], dtype=np.float32), 'description': 'Move up'},
            'Key.left': {'action': np.array([-1.0, 0.0], dtype=np.float32), 'description': 'Move left'},
            'Key.down': {'action': np.array([0.0, -1.0], dtype=np.float32), 'description': 'Move down'},
            'Key.right': {'action': np.array([1.0, 0.0], dtype=np.float32), 'description': 'Move right'},
        }
        
        # Track the currently active directional keys - initialize before parent constructor
        self.active_keys = set()
        
        # Call parent constructor after initializing necessary attributes
        super().__init__(env, agent_name, version, key_mappings)
    
    def _get_default_action(self):
        """
        Get the default action when no key is pressed.
        
        Returns:
            np.array: The default action (zeros)
        """
        # For point maze, typically a 2D vector [x, y]
        # Make sure we explicitly return a numpy array with shape (2,)
        return np.zeros(2, dtype=np.float32)
    
    def _update_action(self, key_char):
        """
        Update the current action based on a key press.
        
        Parameters:
            key_char (str): The character of the key that was pressed
        """
        if key_char in self.key_mappings:
            # Add the key to active keys
            self.active_keys.add(key_char)
            
            # Recalculate the current action based on all active keys
            self._recalculate_action()
    
    def _reset_action(self, key_char):
        """
        Reset the action component associated with a released key.
        
        Parameters:
            key_char (str): The character of the key that was released
        """
        if key_char in self.active_keys:
            # Remove the key from active keys
            self.active_keys.remove(key_char)
            
            # Recalculate the current action based on remaining active keys
            self._recalculate_action()
    
    def _recalculate_action(self):
        """
        Recalculate the current action based on all active keys.
        This allows for diagonal movement when multiple keys are pressed.
        """
        # Start with zero action
        action = np.zeros(2, dtype=np.float32)
        
        # Add the effect of each active key
        for key in self.active_keys:
            if key in self.key_mappings:
                action += self.key_mappings[key]['action']
        
        # Normalize if non-zero to ensure consistent speed in all directions
        norm = np.linalg.norm(action)
        if norm > 0:
            action = action / norm
        
        # Apply action scale
        action *= self.action_scale
        
        # Update the current action
        self.current_action = action


