import gymnasium as gym
from typing import List, Type, Dict, Any, Union
from omegaconf import DictConfig


class ComposeWrapper(gym.Wrapper):
    """
    A wrapper that composes multiple wrappers onto a gym environment.
    
    This eliminates the need for nested .env calls and makes it easy to configure
    multiple wrappers in a clean way (e.g., through Hydra config).
    
    Args:
        env: The base gym environment
        wrappers: List of wrapper classes, (wrapper_class, kwargs) tuples, or DictConfig objects
        env_name: Optional string name for the environment (stored for reference)
        
    Example:
        # Simple usage
        env = ComposeWrapper(
            base_env,
            [AtariPreprocessing, FrameStack]
        )
        
        # With wrapper arguments
        env = ComposeWrapper(
            base_env,
            [
                (AtariPreprocessing, {'frame_skip': 4}),
                (FrameStack, {'num_stack': 4})
            ]
        )
        
        # Access base environment directly
        base_env = env.base_env
    """
    
    def __init__(
        self, 
        env: gym.Env, 
        wrappers: List[Union[Type[gym.Wrapper], tuple, Dict[str, Any], DictConfig]],
        env_name: str = None
    ):
        self.base_env = env  # Store reference to original environment
        self.env_name = env_name  # Store environment name
        
        # Apply wrappers in sequence
        wrapped_env = env
        for wrapper_spec in wrappers:
            print(wrapper_spec)
            if isinstance(wrapper_spec, (dict, DictConfig)) and 'class_path' in wrapper_spec:
                # Handle class_path configuration - convert DictConfig to dict if needed
                if hasattr(wrapper_spec, '_content'):  # OmegaConf DictConfig
                    wrapper_config = dict(wrapper_spec)
                else:
                    wrapper_config = wrapper_spec.copy()
                    
                # Remove class_path and instantiate with the current env
                class_path = wrapper_config.pop('class_path')
                # Import the wrapper class
                module_path, class_name = class_path.rsplit('.', 1)
                module = __import__(module_path, fromlist=[class_name])
                wrapper_class = getattr(module, class_name)
                wrapped_env = wrapper_class(wrapped_env, **wrapper_config)
            elif isinstance(wrapper_spec, (dict, DictConfig)) and '_target_' in wrapper_spec:
                # Handle legacy _target_ configuration for backward compatibility
                if hasattr(wrapper_spec, '_content'):  # OmegaConf DictConfig
                    wrapper_config = dict(wrapper_spec)
                else:
                    wrapper_config = wrapper_spec.copy()
                    
                # Remove _target_ and instantiate with the current env
                target = wrapper_config.pop('_target_')
                # Import the wrapper class
                module_path, class_name = target.rsplit('.', 1)
                module = __import__(module_path, fromlist=[class_name])
                wrapper_class = getattr(module, class_name)
                wrapped_env = wrapper_class(wrapped_env, **wrapper_config)
            elif isinstance(wrapper_spec, tuple):
                wrapper_class, wrapper_kwargs = wrapper_spec
                wrapped_env = wrapper_class(wrapped_env, **wrapper_kwargs)
            else:
                wrapper_class = wrapper_spec
                wrapped_env = wrapper_class(wrapped_env)
        
        # Initialize the parent Wrapper class with the fully wrapped environment
        super().__init__(wrapped_env)
        
        # Store wrapper classes for inspection
        self.wrapper_classes = []
        for wrapper_spec in wrappers:
            if isinstance(wrapper_spec, (dict, DictConfig)) and 'class_path' in wrapper_spec:
                class_path = wrapper_spec['class_path']
                module_path, class_name = class_path.rsplit('.', 1)
                module = __import__(module_path, fromlist=[class_name])
                self.wrapper_classes.append(getattr(module, class_name))
            elif isinstance(wrapper_spec, (dict, DictConfig)) and '_target_' in wrapper_spec:
                target = wrapper_spec['_target_']
                module_path, class_name = target.rsplit('.', 1)
                module = __import__(module_path, fromlist=[class_name])
                self.wrapper_classes.append(getattr(module, class_name))
            elif isinstance(wrapper_spec, tuple):
                self.wrapper_classes.append(wrapper_spec[0])
            else:
                self.wrapper_classes.append(wrapper_spec)
    
    def get_wrapper(self, wrapper_class: Type[gym.Wrapper]) -> gym.Wrapper:
        """
        Get a specific wrapper instance from the composed environment.
        
        Args:
            wrapper_class: The wrapper class to find
            
        Returns:
            The wrapper instance if found
            
        Raises:
            ValueError: If the wrapper is not found in the composition
        """
        current_env = self.env
        while hasattr(current_env, 'env'):
            if isinstance(current_env, wrapper_class):
                return current_env
            current_env = current_env.env
        
        # Check if the base environment is the wrapper we're looking for
        if isinstance(current_env, wrapper_class):
            return current_env
            
        raise ValueError(f"Wrapper {wrapper_class.__name__} not found in composition")
    
    def has_wrapper(self, wrapper_class: Type[gym.Wrapper]) -> bool:
        """
        Check if a specific wrapper is in the composition.
        
        Args:
            wrapper_class: The wrapper class to check for
            
        Returns:
            True if the wrapper is found, False otherwise
        """
        try:
            self.get_wrapper(wrapper_class)
            return True
        except ValueError:
            return False
    
    def unwrap_to(self, wrapper_class: Type[gym.Wrapper]) -> gym.Env:
        """
        Unwrap the environment to a specific wrapper level.
        
        Args:
            wrapper_class: The wrapper class to unwrap to
            
        Returns:
            The environment at the specified wrapper level
        """
        return self.get_wrapper(wrapper_class)
    
    def __repr__(self) -> str:
        wrapper_names = [cls.__name__ for cls in self.wrapper_classes]
        env_name_str = f" ({self.env_name})" if self.env_name else ""
        return f"ComposeWrapper({self.base_env.__class__.__name__}{env_name_str} + {wrapper_names})"
