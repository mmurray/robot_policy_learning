import os
import time
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from rpl.trainers.base_trainer import BaseTrainer
# from util.scheduler import CosineAnnealingWarmupRestarts

class DQLTrainer(BaseTrainer):
    """
    Diffusion Q-Learning Trainer.
    Learns a critic Q-function and updates the actor with diffusion-based learning.
    """

    def __init__(self, batch_size, epochs, learning_rate, run_name, act_steps=1, gamma=0.99, replay_ratio=1.0,
                 n_critic_warmup_itr=1000, max_grad_norm=None, eta=1.0, target_ema_rate=0.005,
                 lr_scheduler_config=None, output_dir="checkpoints"):
        super().__init__(batch_size, epochs, learning_rate, run_name, output_dir)
        self.act_steps = act_steps
        self.gamma = gamma
        self.replay_ratio = replay_ratio
        self.n_critic_warmup_itr = n_critic_warmup_itr
        self.max_grad_norm = max_grad_norm
        self.eta = eta
        self.target_ema_rate = target_ema_rate
        self.lr_scheduler_config = lr_scheduler_config or {
            "first_cycle_steps": 1000,
            "cycle_mult": 1.0,
            "max_lr": learning_rate,
            "min_lr": learning_rate * 0.1,
            "warmup_steps": 100,
            "gamma": 1.0,
        }
        self.writer = SummaryWriter(log_dir=os.path.join(output_dir, 'tensorboard', run_name))

    def train(self, model, train_dataset):
        model.cuda()

        # Optimizers
        actor_optimizer = torch.optim.AdamW(model.actor.parameters(), lr=self.learning_rate)
        critic_optimizer = torch.optim.AdamW(model.critic.parameters(), lr=self.learning_rate)

        # Learning rate schedulers
        # actor_lr_scheduler = CosineAnnealingWarmupRestarts(
        #     actor_optimizer,
        #     first_cycle_steps=self.lr_scheduler_config["first_cycle_steps"],
        #     cycle_mult=self.lr_scheduler_config["cycle_mult"],
        #     max_lr=self.lr_scheduler_config["max_lr"],
        #     min_lr=self.lr_scheduler_config["min_lr"],
        #     warmup_steps=self.lr_scheduler_config["warmup_steps"],
        #     gamma=self.lr_scheduler_config["gamma"],
        # )
        # critic_lr_scheduler = CosineAnnealingWarmupRestarts(
        #     critic_optimizer,
        #     first_cycle_steps=self.lr_scheduler_config["first_cycle_steps"],
        #     cycle_mult=self.lr_scheduler_config["cycle_mult"],
        #     max_lr=self.lr_scheduler_config["max_lr"],
        #     min_lr=self.lr_scheduler_config["min_lr"],
        #     warmup_steps=self.lr_scheduler_config["warmup_steps"],
        #     gamma=self.lr_scheduler_config["gamma"],
        # )

        # Replay buffer (assumed to be handled via train_dataset)
        train_dataloader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            model.train()
            total_loss_actor, total_loss_critic, total_rewards = 0, 0, 0
            epoch_start_time = time.time()
            progress_bar = tqdm(range(int(len(train_dataloader) * self.replay_ratio)), desc=f"Epoch {epoch}")

            for _ in progress_bar:
                # Sample batch
                batch = next(iter(train_dataloader))
                observations, actions, rewards, next_observations, dones = batch

                # Move data to GPU
                observations = {key: val.cuda() for key, val in observations.items()}
                actions = actions.cuda()
                rewards = rewards.cuda()
                next_observations = {key: val.cuda() for key, val in next_observations.items()}
                dones = dones.cuda()

                # Critic update
                critic_optimizer.zero_grad()
                loss_critic = model.loss_critic(observations, next_observations, actions, rewards, dones, self.gamma)
                loss_critic.backward()
                critic_optimizer.step()

                # Actor update
                actor_optimizer.zero_grad()
                loss_actor = model.loss_actor(observations, self.eta, self.act_steps)
                loss_actor.backward()

                # Clip gradients if needed
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.actor.parameters(), self.max_grad_norm)

                if epoch >= self.n_critic_warmup_itr:
                    actor_optimizer.step()

                # Update target critic
                model.update_target_critic(self.target_ema_rate)

                # Track losses and rewards
                total_loss_critic += loss_critic.item()
                total_loss_actor += loss_actor.item()
                total_rewards += rewards.sum().item()
                progress_bar.set_postfix(loss_actor=loss_actor.item(), loss_critic=loss_critic.item())

            # Step the learning rate schedulers
            # actor_lr_scheduler.step()
            # critic_lr_scheduler.step()

            # Log average losses and rewards
            avg_loss_actor = total_loss_actor / len(progress_bar)
            avg_loss_critic = total_loss_critic / len(progress_bar)
            avg_rewards = total_rewards / len(progress_bar)
            epoch_duration = time.time() - epoch_start_time

            self.writer.add_scalar("Loss/Actor", avg_loss_actor, epoch)
            self.writer.add_scalar("Loss/Critic", avg_loss_critic, epoch)
            self.writer.add_scalar("Rewards/Average", avg_rewards, epoch)
            self.writer.add_scalar("Time/Epoch", epoch_duration, epoch)

            print(f"Epoch {epoch}: Avg Loss Actor = {avg_loss_actor}, Avg Loss Critic = {avg_loss_critic}, Avg Rewards = {avg_rewards}, Duration = {epoch_duration:.2f} seconds")

            # Save checkpoints
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(model, epoch)

        # Save final model
        self.save_final_model(model)
        self.writer.close()
