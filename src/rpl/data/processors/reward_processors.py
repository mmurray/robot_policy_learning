import numpy as np



class DenseInterventionRewardProcessor:
    def __init__(self, pre_intervention_steps=5):
        self.pre_intervention_steps = pre_intervention_steps
        pass

    def process(self, reward_trajs_split):
        densified_trajs = []

        for traj in reward_trajs_split:
            dense_traj = np.linspace(0, 1, len(traj))  # linear ramp from 0 to 1

            # Find indices where intervention happens (-1 reward)
            intervention_idxs = np.where(traj == -1)[0]

            for idx in intervention_idxs:
                # DO NOT modify the intervention step itself—it keeps its dense reward.

                # Decay the previous N steps down to 0
                start_idx = max(0, idx - self.pre_intervention_steps)
                decay_steps = idx - start_idx

                if decay_steps > 0:
                    decay_ramp = np.linspace(dense_traj[start_idx], -0.25, decay_steps, endpoint=False)
                    dense_traj[start_idx:idx] = decay_ramp
                dense_traj[idx] = -1

            densified_trajs.append(dense_traj)

        return densified_trajs


class LastInterventionRewardProcessor:
    def __init__(self, bad_reward=0, good_reward=1, intervention_reward=-1):
        """
        Args:
            bad_reward: Reward for steps before last intervention (default: 0)
            good_reward: Reward for steps after last intervention (default: 1) 
            intervention_reward: Reward for the intervention step itself (default: -1)
                - This reflects the quality of the agent's action at t-1 that caused intervention
                - The expert's action at this timestep will be evaluated by the next reward
        """
        self.bad_reward = bad_reward
        self.good_reward = good_reward
        self.intervention_reward = intervention_reward
    
    def process(self, reward_trajs_split):
        processed_trajs = []
        
        for traj in reward_trajs_split:
            traj = np.array(traj)
            processed_traj = np.copy(traj)
            
            # Check if trajectory was successful (ends with 1)
            if len(traj) == 0 or traj[-1] != 1:
                # Failed trajectory - everything gets 0
                processed_traj[:] = 0
            else:
                # Successful trajectory - apply intervention logic
                # Find all intervention indices (-1 rewards)
                intervention_idxs = np.where(traj == -1)[0]
                
                if len(intervention_idxs) > 0:
                    # Find the LAST intervention
                    last_intervention_idx = intervention_idxs[-1]
                    
                    # Everything before last intervention is bad
                    processed_traj[:last_intervention_idx] = self.bad_reward
                    
                    # The intervention step itself
                    processed_traj[last_intervention_idx] = self.intervention_reward
                    
                    # Everything after last intervention is good
                    processed_traj[last_intervention_idx + 1:] = self.good_reward
                else:
                    # No interventions - everything is good
                    processed_traj[:] = self.good_reward
                
            processed_trajs.append(processed_traj)
            
        return processed_trajs