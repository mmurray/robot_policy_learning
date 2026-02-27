from abc import ABC, abstractmethod

class BaseAgent(ABC):
    """Base class for all agents.

    Convention: observations and actions always carry a batch dimension.
    B=1 for single-env usage. Wrapping/unwrapping happens at the script boundary.
    """

    def __init__(self, env=None, agent_name=None, version=None):
        self.env = env
        self.agent_name = agent_name
        self.version = version

    @abstractmethod
    def act(self, observation, eval_mode=False):
        """Select actions for a batch of observations.

        Args:
            observation: dict[str, ndarray(B, ...)] — batched observations.
            eval_mode: if True, use deterministic/greedy action selection.

        Returns:
            dict with at least 'actions': ndarray(B, [T,] action_dim).
            Optional keys: 'interventions', 'takeovers', 'rewards', 'idle'.
        """
        pass

    @abstractmethod
    def reset(self, observation):
        """Reset agent state at the start of a new episode.

        Args:
            observation: dict[str, ndarray(B, ...)] — batched initial observations.
        """
        pass
