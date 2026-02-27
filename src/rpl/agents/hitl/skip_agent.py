import numpy as np
import threading
import time
from pynput import keyboard
from rpl.agents.base_agent import BaseAgent


class SkipAgent(BaseAgent):
    """
    A wrapper agent that adds skip functionality to any existing agent.
    Press spacebar to skip the current episode.
    """
    
    def __init__(self, wrapped_agent, agent_name=None, version=None, **kwargs):
        """
        Initialize the SkipAgent wrapper.
        
        Parameters:
            wrapped_agent: The agent to wrap (must implement BaseAgent interface)
            agent_name (str, optional): Name override for the agent
            version (str, optional): Version override for the agent
        """
        # Use wrapped agent's properties if not overridden
        final_agent_name = agent_name if agent_name is not None else f"Skip_{wrapped_agent.agent_name}"
        final_version = version if version is not None else wrapped_agent.version
        
        super().__init__(wrapped_agent.env, final_agent_name, final_version)
        
        self.wrapped_agent = wrapped_agent
        self.lock = threading.Lock()

        # TODO: only if there is a model
        self.model = wrapped_agent.model
        
        # Skip functionality
        self.skip_requested = False
        
        # Initialize keyboard listener for spacebar
        self.keyboard_listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release
        )
        self.keyboard_listener.start()
        
        print(f"Initialized {self.agent_name} v{self.version}")
        print("Skip Controls:")
        print("  SPACEBAR: Skip current episode")
        print()
    
    def _on_press(self, key):
        """
        Handle key press events.
        
        Parameters:
            key: The key that was pressed
        """
        try:
            # Check for spacebar
            if key == keyboard.Key.space:
                with self.lock:
                    if not self.skip_requested:
                        self.skip_requested = True
                        print("\n[SKIP] Spacebar pressed - episode will be skipped!")
        except AttributeError:
            # Handle any key parsing issues
            pass
    
    def _on_release(self, key):
        """
        Handle key release events.
        
        Parameters:
            key: The key that was released
        """
        # No action needed on key release for skip functionality
        pass
    
    def act(self, observation, eval_mode=False, **kwargs):
        """
        Get action from wrapped agent and check for skip requests.
        
        Parameters:
            observation: The current observation from the environment
            eval_mode (bool): Whether to run in evaluation mode
        
        Returns:
            dict: Action dictionary with potential skip flag
        """
        # Get action from wrapped agent
        action_data = self.wrapped_agent.act(observation, eval_mode, **kwargs)
        
        # Check if skip was requested
        with self.lock:
            if self.skip_requested:
                # Add skip flag to action data
                action_data['skip_episode'] = True
                # Reset the skip flag
                self.skip_requested = False
            else:
                action_data['skip_episode'] = False
        
        return action_data
    
    def reset(self, observation=None):
        """
        Reset both the wrapper and wrapped agent.
        
        Parameters:
            observation: The initial observation from the reset environment
        """
        # Reset skip state
        with self.lock:
            self.skip_requested = False
        
        # Reset wrapped agent
        self.wrapped_agent.reset(observation)
    
    def check_skip_requested(self):
        """
        Check if a skip was requested and reset the flag.
        This method can be called from the data collection loop.
        
        Returns:
            bool: True if skip was requested, False otherwise
        """
        with self.lock:
            if self.skip_requested:
                self.skip_requested = False
                return True
            return False
    
    def __del__(self):
        """
        Clean up resources when the agent is deleted.
        """
        if hasattr(self, 'keyboard_listener') and self.keyboard_listener.is_alive():
            self.keyboard_listener.stop()
        
        # Clean up wrapped agent if it has cleanup methods
        if hasattr(self.wrapped_agent, '__del__'):
            try:
                self.wrapped_agent.__del__()
            except:
                pass
