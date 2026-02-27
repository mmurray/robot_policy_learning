from rpl.agents.learned_agent import LearnedAgent

class SyntheticInterventionAgent(LearnedAgent):
    """
    An agent that can switch between a learned policy and an expert policy
    based on the expert model's critic evaluation.
    
    The agent uses the learned policy by default but switches to the expert
    policy when the critic's evaluation falls below a takeover threshold.
    Control returns to the learned policy when the critic's evaluation
    exceeds a release threshold.
    """
    
    def __init__(
        self, 
        env, 
        agent_name, 
        version, 
        model, 
        expert_model,
        takeover_threshold=0.3,
        release_threshold=0.7,
        device="cuda:0", 
        deterministic=True
    ):
        # Initialize the parent LearnedAgent
        super().__init__(env, agent_name, version, model, device, deterministic)
        
        # Store the expert model and thresholds
        self.expert_model = expert_model
        self.takeover_threshold = takeover_threshold
        self.release_threshold = release_threshold
        
        # Set expert model to evaluation mode and move to device
        self.expert_model.actor.eval()
        self.expert_model.critic.eval()
        self.expert_model.actor.to(self.device)
        self.expert_model.critic.to(self.device)
        
        # Track which policy is currently active
        self.using_expert = False
    
