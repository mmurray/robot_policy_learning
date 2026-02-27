import os
import torch
import numpy as np
from rpl.agents.learned_agent import LearnedAgent

class PointMazeSyntheticInterventionAgent(LearnedAgent):
    """
    An agent that switches between a learned policy and an expert policy
    based on deviation from an optimal trajectory in a 2D point maze,
    or based on scores from a learned intervention_model.
    
    Now includes mock classification performance simulation via configurable
    precision, recall, and accuracy parameters.
    """

    def __init__(
        self,
        env,
        agent_name,
        version,
        model,
        expert_agent,
        takeover_threshold=0.2,
        release_threshold=0.1,
        reward_intervention=-1.0,
        device="cuda:0",
        deterministic=False,
        intervention_rate=0.5,
        intervention_model=None,
        # NEW: Mock classification performance parameters
        mock_precision=1.0,  # Probability that a predicted intervention is actually needed
        mock_recall=1.0,     # Probability of detecting an intervention when it's actually needed
        mock_accuracy=1.0,   # Overall accuracy (alternative to precision/recall)
        use_accuracy_mode=False,  # If True, use accuracy instead of precision/recall
        random_seed=None,    # For reproducible mock classification errors
        # NEW: Expert accuracy parameters
        expert_accuracy=1.0,  # Probability that expert provides optimal action
        expert_error_mode='learned_policy',  # 'learned_policy', 'random_action', or 'gaussian_noise'
        expert_noise_std=0.1,  # Standard deviation for Gaussian noise (if using 'gaussian_noise' mode)
        expert_error_burst_length=3,  # Number of consecutive steps to error when expert fails
        decision_cooldown=5,  # Steps to wait before reconsidering same decision type
    ):
        super().__init__(env, agent_name, version, model, device, deterministic)

        self.expert_agent = expert_agent
        self.takeover_threshold = takeover_threshold
        self.release_threshold = release_threshold
        self.reward_intervention = reward_intervention
        self.intervention_rate = intervention_rate
        self.intervention_model = intervention_model
        self.device = device

        # Mock classification performance parameters
        self.mock_precision = np.clip(mock_precision, 0.0, 1.0)
        self.mock_recall = np.clip(mock_recall, 0.0, 1.0)
        self.mock_accuracy = np.clip(mock_accuracy, 0.0, 1.0)
        self.use_accuracy_mode = use_accuracy_mode
        
        # Expert accuracy parameters
        self.expert_accuracy = np.clip(expert_accuracy, 0.0, 1.0)
        self.expert_error_mode = expert_error_mode
        self.expert_noise_std = expert_noise_std
        self.expert_error_burst_length = expert_error_burst_length
        self.expert_error_steps_remaining = 0  # Track remaining error steps
        self.decision_cooldown = decision_cooldown
        
        # Set up random number generator for consistent mock errors
        if random_seed is not None:
            self.mock_rng = np.random.RandomState(random_seed)
        else:
            self.mock_rng = np.random.RandomState()

        if self.intervention_model:
            self.intervention_model.eval()
            self.intervention_model.to(self.device)

        self.start_pos = None
        self.goal_pos = None
        self.using_expert = None
        self.allow_intervention = None
        self.prev_using_expert = None

        # Statistics tracking for mock classification performance
        self.true_positives = 0
        self.false_positives = 0
        self.true_negatives = 0
        self.false_negatives = 0
        
        # Statistics tracking for expert accuracy
        self.expert_correct_actions = 0
        self.expert_total_actions = 0
        
        # Decision tracking to prevent re-decisions
        self.last_takeover_decision_step = None  # Track when we last made a takeover decision
        self.last_release_decision_step = None   # Track when we last made a release decision
        self.decision_cooldown = 5  # Steps to wait before reconsidering same decision
        self.current_step = 0  # Track current timestep

    def reset(self, observation):
        """
        Call this method at the start of each episode to store the optimal path
        and randomly choose which envs are eligible for intervention.
        """
        state = observation['state']
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()

        # Use timestep 0 for both start and goal
        self.start_pos = state[:, 0, 0:2]  # (B, 2)
        self.goal_pos = state[:, 0, 4:6]  # (B, 2)
        batch_size = self.start_pos.shape[0]
        self.using_expert = np.zeros((batch_size,), dtype=bool)
        self.prev_using_expert = np.zeros((batch_size,), dtype=bool)

        # Randomly select which elements are allowed to intervene
        if batch_size == 1:
            # For single env, randomly decide each episode if intervention is allowed
            self.allow_intervention = self.mock_rng.random(1) < self.intervention_rate
        else:
            # For multiple envs, use proportional approach
            num_allowed = int(np.round(self.intervention_rate * batch_size))
            mask = np.zeros(batch_size, dtype=bool)
            mask[:num_allowed] = True
            np.random.shuffle(mask)
            self.allow_intervention = mask
        
        # Reset decision tracking for new episode
        self.last_takeover_decision_step = np.full(batch_size, -self.decision_cooldown - 1, dtype=int)
        self.last_release_decision_step = np.full(batch_size, -self.decision_cooldown - 1, dtype=int)
        self.current_step = 0

    def _distance_from_optimal_path(self, current_pos):
        a = self.start_pos
        b = self.goal_pos
        p = current_pos
        ab = b - a
        ap = p - a

        cross = ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]
        norm_ab = np.linalg.norm(ab, axis=1) + 1e-8
        return np.abs(cross) / norm_ab

    def _intervention_scores(self, observation):
        """Returns scores in [0, 1] from the intervention model."""
        with torch.no_grad():
            cond = {
                'state': torch.tensor(observation['state'], dtype=torch.float32, device=self.device),
            }
            if self.intervention_model.action_seq_len > 0:
                cond['action'] = torch.tensor(observation['action'], dtype=torch.float32, device=self.device)

            logits = self.intervention_model(cond)
            scores = torch.sigmoid(logits).cpu().numpy()
        return scores

    def _apply_mock_classification_errors(self, true_takeover_needed, true_release_needed):
        """
        Apply mock classification errors to takeover and release decisions separately.
        
        Args:
            true_takeover_needed: Boolean array indicating where takeover is actually needed
            true_release_needed: Boolean array indicating where release is actually needed
            
        Returns:
            predicted_takeover: Boolean array with takeover classification errors applied
            predicted_release: Boolean array with release classification errors applied
        """
        batch_size = len(true_takeover_needed)
        
        # Apply errors to takeover decisions
        predicted_takeover = self._apply_classification_errors_to_decisions(
            true_takeover_needed, decision_type="takeover"
        )
        
        # For simplicity, assume release decisions are perfect (you could extend this)
        # In practice, release decisions might be based on different criteria
        predicted_release = true_release_needed
        
        return predicted_takeover, predicted_release

    def _apply_classification_errors_to_decisions(self, true_decisions_needed, decision_type="takeover"):
        """
        Apply classification errors to a specific type of decision.
        
        Args:
            true_decisions_needed: Boolean array indicating ground truth decisions
            decision_type: String identifier for logging/debugging
            
        Returns:
            predicted_decisions: Boolean array with classification errors applied
        """
        batch_size = len(true_decisions_needed)
        
        if self.use_accuracy_mode:
            # Simple accuracy-based approach: randomly flip predictions based on accuracy
            correct_predictions = self.mock_rng.random(batch_size) < self.mock_accuracy
            predicted_decisions = np.where(
                correct_predictions,
                true_decisions_needed,
                ~true_decisions_needed
            )
        else:
            # Precision/Recall based approach
            predicted_decisions = np.zeros(batch_size, dtype=bool)
            
            # Apply recall: for cases where decision is actually needed
            true_positive_mask = true_decisions_needed
            if np.any(true_positive_mask):
                detected = self.mock_rng.random(np.sum(true_positive_mask)) < self.mock_recall
                predicted_decisions[true_positive_mask] = detected
            
            # Apply precision: add false positives to achieve target precision
            true_negatives_mask = ~true_decisions_needed
            true_positives = np.sum(predicted_decisions)
            
            if self.mock_precision < 1.0 and true_positives > 0 and np.any(true_negatives_mask):
                # Calculate how many false positives we need to achieve target precision
                # precision = TP / (TP + FP), so FP = TP * (1/precision - 1)
                target_false_positives = int(true_positives * (1.0 / self.mock_precision - 1.0))
                available_false_positives = np.sum(true_negatives_mask)
                target_false_positives = min(target_false_positives, available_false_positives)
                
                if target_false_positives > 0:
                    # Randomly select false positives from true negatives
                    false_positive_candidates = np.where(true_negatives_mask)[0]
                    false_positive_indices = self.mock_rng.choice(
                        false_positive_candidates,
                        size=target_false_positives,
                        replace=False
                    )
                    predicted_decisions[false_positive_indices] = True
        
        # Update statistics for tracking (only for takeover decisions to avoid double counting)
        if decision_type == "takeover":
            self._update_classification_stats(true_decisions_needed, predicted_decisions)
        
        return predicted_decisions

    def _apply_expert_errors(self, expert_actions, learned_actions, using_expert_mask):
        """
        Apply expert accuracy degradation by mixing in learned policy actions or noise.
        Now includes consecutive error bursts for more realistic expert degradation.
        
        Args:
            expert_actions: Actions from the expert policy
            learned_actions: Actions from the learned policy  
            using_expert_mask: Boolean mask for which environments are using expert
            
        Returns:
            modified_expert_actions: Expert actions with errors applied
        """
        if self.expert_accuracy >= 1.0:
            # Perfect expert, no modifications needed
            self.expert_correct_actions += np.sum(using_expert_mask)
            self.expert_total_actions += np.sum(using_expert_mask)
            return expert_actions
        
        batch_size = expert_actions.shape[0]
        modified_expert_actions = expert_actions.copy()
        
        # Only apply errors where we're actually using the expert
        expert_indices = np.where(using_expert_mask)[0]
        
        if len(expert_indices) > 0:
            # Check if we're in the middle of an error burst
            if self.expert_error_steps_remaining > 0:
                # Continue the current error burst - apply errors to all current expert actions
                error_indices = expert_indices
                self.expert_error_steps_remaining -= 1
                expert_correct = np.zeros(len(expert_indices), dtype=bool)  # All errors during burst
            else:
                # Normal error checking - potentially start new error bursts
                expert_correct = self.mock_rng.random(len(expert_indices)) < self.expert_accuracy
                error_indices = expert_indices[~expert_correct]
                
                # If we're starting new errors, begin an error burst
                if len(error_indices) > 0:
                    self.expert_error_steps_remaining = self.expert_error_burst_length - 1  # -1 because this step counts
            
            # Apply errors to the determined indices
            if len(error_indices) > 0:
                if self.expert_error_mode == 'learned_policy':
                    # Use learned policy action instead of expert action
                    modified_expert_actions[error_indices] = learned_actions[error_indices]
                    
                elif self.expert_error_mode == 'random_action':
                    # Generate random actions (assuming continuous action space)
                    action_shape = expert_actions[error_indices].shape
                    random_actions = self.mock_rng.uniform(-1, 1, size=action_shape)
                    modified_expert_actions[error_indices] = random_actions
                    
                elif self.expert_error_mode == 'gaussian_noise':
                    # Add Gaussian noise to expert actions
                    noise_shape = expert_actions[error_indices].shape
                    noise = self.mock_rng.normal(0, self.expert_noise_std, size=noise_shape)
                    modified_expert_actions[error_indices] += noise
                    # Clip to reasonable action bounds (adjust as needed for your environment)
                    modified_expert_actions[error_indices] = np.clip(
                        modified_expert_actions[error_indices], -1, 1
                    )
                
                else:
                    raise ValueError(f"Unknown expert_error_mode: {self.expert_error_mode}")
            
            # Update statistics (count this step's performance)
            if self.expert_error_steps_remaining == 0:
                # Only count as correct if we made the decision this step (not continuing a burst)
                self.expert_correct_actions += np.sum(expert_correct)
            else:
                # During a burst, all actions are errors
                pass  # expert_correct is already all False
                
            self.expert_total_actions += len(expert_indices)
        
        return modified_expert_actions
    def _update_classification_stats(self, true_labels, predicted_labels):
        """Update classification statistics for monitoring performance."""
        self.true_positives += np.sum(true_labels & predicted_labels)
        self.false_positives += np.sum(~true_labels & predicted_labels)
        self.true_negatives += np.sum(~true_labels & ~predicted_labels)
        self.false_negatives += np.sum(true_labels & ~predicted_labels)

    def get_expert_accuracy(self):
        """Get current expert accuracy."""
        if self.expert_total_actions == 0:
            return 1.0  # No expert actions taken yet
        return self.expert_correct_actions / self.expert_total_actions

    def get_classification_metrics(self):
        """Get current classification performance metrics."""
        total = self.true_positives + self.false_positives + self.true_negatives + self.false_negatives
        if total == 0:
            return {"precision": 0, "recall": 0, "accuracy": 0, "f1": 0}
        
        precision = self.true_positives / (self.true_positives + self.false_positives) if (self.true_positives + self.false_positives) > 0 else 0
        recall = self.true_positives / (self.true_positives + self.false_negatives) if (self.true_positives + self.false_negatives) > 0 else 0
        accuracy = (self.true_positives + self.true_negatives) / total
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "accuracy": accuracy,
            "f1": f1,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
            "expert_accuracy": self.get_expert_accuracy(),
            "expert_correct_actions": self.expert_correct_actions,
            "expert_total_actions": self.expert_total_actions
        }

    def reset_classification_stats(self):
        """Reset classification statistics."""
        self.true_positives = 0
        self.false_positives = 0
        self.true_negatives = 0
        self.false_negatives = 0
        self.expert_correct_actions = 0
        self.expert_total_actions = 0
        # Note: Don't reset decision tracking here as it's episode-specific

    def act(self, observation, eval_mode=False, **kwargs):
        state = observation['state']
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()

        agent_pos = state[:, -1, 0:2]  # use most recent position
        batch_size = state.shape[0]
        obs_tensor = self.preprocess_observation(observation)
        
        # Increment step counter
        self.current_step += 1

        with torch.no_grad():
            learned_sample = self.model(obs_tensor, deterministic=self.deterministic or eval_mode, **kwargs)
            learned_actions = self.postprocess_action(learned_sample)

            if eval_mode:
                action = learned_actions
                interventions = np.zeros((batch_size,), dtype=np.float32)
                takeovers = np.zeros((batch_size,), dtype=np.float32)
                rewards = np.zeros((batch_size,), dtype=np.float32)
            else:
                # Get ground truth intervention signals
                if self.intervention_model:
                    scores = self._intervention_scores(observation)  # scores in [0, 1]
                    deviation = scores
                else:
                    deviation = self._distance_from_optimal_path(agent_pos)

                # Determine ground truth TAKEOVER and RELEASE opportunities (not decisions yet)
                takeover_opportunity = (~self.using_expert) & (deviation >= self.takeover_threshold)
                takeover_opportunity &= self.allow_intervention
                
                release_opportunity = self.using_expert & (deviation <= self.release_threshold)

                # Only make decisions if enough time has passed since last decision of same type
                can_make_takeover_decision = (self.current_step - self.last_takeover_decision_step) >= self.decision_cooldown
                can_make_release_decision = (self.current_step - self.last_release_decision_step) >= self.decision_cooldown
                
                # Actual decision points (opportunity + enough time passed)
                true_takeover_needed = takeover_opportunity & can_make_takeover_decision
                true_release_needed = release_opportunity & can_make_release_decision

                # Apply mock classification errors to ACTUAL DECISION POINTS only
                if (self.mock_precision < 1.0 or self.mock_recall < 1.0 or self.mock_accuracy < 1.0):
                    predicted_takeover, predicted_release = self._apply_mock_classification_errors(
                        true_takeover_needed, true_release_needed
                    )
                else:
                    # Perfect classification
                    predicted_takeover = true_takeover_needed
                    predicted_release = true_release_needed

                # Update decision timestamps for environments that made decisions
                takeover_decision_made = np.any([true_takeover_needed, predicted_takeover], axis=0)
                release_decision_made = np.any([true_release_needed, predicted_release], axis=0)
                
                self.last_takeover_decision_step = np.where(
                    takeover_decision_made, 
                    self.current_step, 
                    self.last_takeover_decision_step
                )
                self.last_release_decision_step = np.where(
                    release_decision_made,
                    self.current_step,
                    self.last_release_decision_step
                )

                # Update expert usage based on (potentially mocked) DECISIONS
                self.prev_using_expert = self.using_expert.copy()
                self.using_expert = np.where(predicted_takeover, True, self.using_expert)
                self.using_expert = np.where(predicted_release, False, self.using_expert)

                takeovers = (~self.prev_using_expert & self.using_expert).astype(np.float32)

                expert_sample = self.expert_agent.act(obs_tensor, eval_mode=True)
                expert_actions = expert_sample['actions']
                
                # Apply expert accuracy degradation
                expert_actions = self._apply_expert_errors(
                    expert_actions, learned_actions, self.using_expert
                )

                using_expert_np = self.using_expert.astype(np.float32)[:, None, None]
                action = expert_actions * using_expert_np + learned_actions * (1 - using_expert_np)

                interventions = self.using_expert.astype(np.float32)
                rewards = np.zeros((batch_size,), dtype=np.float32)
                
                # Give reward based on PREDICTED takeover decisions (what actually happened)
                rewards[predicted_takeover] = self.reward_intervention

        return {
            'actions': action,
            'interventions': interventions,
            'takeovers': takeovers,
            'rewards': rewards,
        }