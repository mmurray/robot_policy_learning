import os
import torch
import numpy as np
from omegaconf import OmegaConf
from rpl.agents.base_agent import BaseAgent
from rpl.utils.config_utils import load_config_from_file, instantiate

class LearnedAgent(BaseAgent):
    """
    An agent that uses a trained model to select actions in an environment.
    Extends the BaseAgent class.
    """
    
    def __init__(self, env=None, agent_name=None, version=None, model=None, device="cuda:0", deterministic=False, return_tensor=False, obs_processors=None):
        super().__init__(env, agent_name, version)
        self.device = device
        self.return_tensor = return_tensor
        self.model = model
        self.model.eval()
        self.model.to(self.device)
        self.deterministic = deterministic
        self.obs_processors = obs_processors or {}

    def preprocess_observation(self, observation):
        """
        Preprocess the observation to match the input format expected by the model.
        Applies processors to corresponding observation keys if defined.

        Parameters:
            observation (dict): The current observation from the environment.
        
        Returns:
            dict: The preprocessed observation.
        """
        obs = {}
        for k, v in observation.items():
            if k in self.obs_processors:
                obs[k] = self.obs_processors[k].process(v).to(self.device).float()
            else:
                obs[k] = torch.tensor(v).to(self.device).float()
        return obs

    def postprocess_action(self, sample):
        """
        Convert the model's output tensor into a format suitable for the environment.

        Parameters:
            sample The raw sample output by the model.
        
        Returns:
            np.array or torch.Tensor: The processed action.
        """
        return sample if self.return_tensor else sample.cpu().detach().numpy()

    def act(self, observation, eval_mode=False, **kwargs):
        """
        Select an action based on the current observation using the trained model.

        Parameters:
            observation (dict): The current observation from the environment.
        
        Returns:
            dict: The action chosen by the model.
        """
        obs_tensor = self.preprocess_observation(observation)
        with torch.no_grad():
            sample = self.model(obs_tensor, deterministic=self.deterministic or eval_mode, **kwargs)
        return {'actions': self.postprocess_action(sample)}

    def reset(self, observation):
        pass
