import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import wandb
import numpy as np

from rpl.trainers.base_trainer import BaseTrainer
from rpl.utils.scheduler_utils import CosineAnnealingWarmupRestarts

class BCTrainer(BaseTrainer):
    """
    Implementation of a Behavioral Cloning (BC) trainer for continuous prediction tasks.
    """
    def __init__(self, batch_size, epochs, learning_rate, weight_decay, first_cycle_steps, warmup_steps, min_lr, **kwargs):
        super().__init__(**kwargs)
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.first_cycle_steps = first_cycle_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr


    def train(self):
        self.model.cuda()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        lr_scheduler = CosineAnnealingWarmupRestarts(
            optimizer,
            first_cycle_steps=self.first_cycle_steps,
            cycle_mult=1.0,
            max_lr=self.learning_rate,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            gamma=1.0,
        )

        train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=4,
            persistent_workers=True,
            # pin_memory=True        # helps with .cuda(non_blocking=True)
        )
        
        if self.val_dataset:
            val_dataloader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            start_time = time.time()
            # progress_bar = tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc=f"Epoch {epoch}")

            train_iter = iter(train_dataloader)
            progress_bar = tqdm(range(len(train_dataloader)), desc=f"Epoch {epoch}")


            train_iter = iter(train_dataloader)
            progress_bar = tqdm(range(len(train_dataloader)), desc=f"Epoch {epoch}")
            for batch_idx in progress_bar:
                # === Start data load timer BEFORE next() ===
                data_start_time = time.time()
                batch = next(train_iter)  # <--- this triggers the data loading
                data_end_time = time.time()
                
                (conditions, actions, _, _, _) = batch
                for key in self.train_dataset.obs_keys:
                    conditions[key] = conditions[key].cuda(non_blocking=True)
                actions = actions.cuda(non_blocking=True)

                if self.train_dataset.action_mean is not None and self.train_dataset.action_std is not None:
                    mean = self.train_dataset.action_mean.to(actions.device)
                    std = self.train_dataset.action_std.to(actions.device)
                    actions = (actions - mean) / (std + 1e-8)

                if batch_idx == 0 and 'd405_rgb' in conditions:
                    img_tensor = conditions['d405_rgb']
                    img_min = img_tensor.min().item()
                    img_max = img_tensor.max().item()
                    img_mean = img_tensor.mean().item()
                    img_std = img_tensor.std().item()

                    self.writer.add_scalar("d405_rgb/min", img_min, epoch)
                    self.writer.add_scalar("d405_rgb/max", img_max, epoch)
                    self.writer.add_scalar("d405_rgb/mean", img_mean, epoch)
                    self.writer.add_scalar("d405_rgb/std", img_std, epoch)

                    if self.use_wandb:
                        wandb.log({
                            "d405_rgb/min": img_min,
                            "d405_rgb/max": img_max,
                            "d405_rgb/mean": img_mean,
                            "d405_rgb/std": img_std,
                        }, step=epoch)

                torch.cuda.synchronize()
                fwd_start_time = time.time()

                optimizer.zero_grad()
                loss = self.model.loss(actions, conditions)
                # pred = self.model.network(actions, torch.zeros(actions.shape[0], dtype=torch.long, device=actions.device), conditions)
                # # if batch_idx < 2:  # only for first few batches
                # #     print("pred[0]", pred[0].detach().cpu())
                # #     print("target[0]", actions[0].detach().cpu())
                # loss = F.mse_loss(pred, actions)
                loss.backward()

                optimizer.step()
                
                torch.cuda.synchronize()
                fwd_end_time = time.time()

                data_time = data_end_time - data_start_time
                train_time = fwd_end_time - fwd_start_time
                total_time = fwd_end_time - data_start_time

                total_loss += loss.item()

                progress_bar.set_postfix(
                    loss=loss.item(),
                    data_time=f"{data_time:.3f}",
                    train_time=f"{train_time:.3f}",
                    total_time=f"{total_time:.3f}",
                )

            epoch_duration = time.time() - start_time
            average_loss = total_loss / len(train_dataloader)

            self.writer.add_scalar("Loss/Train", average_loss, epoch)
            self.writer.add_scalar("Time/Epoch", epoch_duration, epoch)

            print(f"Epoch {epoch}: Average Loss = {average_loss}, Duration = {epoch_duration:.2f} seconds")

            loss_val = None
            if self.val_dataset and epoch % self.val_freq == 0:
                loss_val_epoch = []
                self.model.eval()

                for (conditions, actions, _, _, _) in val_dataloader:
                    # if self.dataset_val.device == "cpu":
                    #     batch_val = batch_to_device(batch_val)

                    for key in self.train_dataset.obs_keys:
                        conditions[key] = conditions[key].cuda(non_blocking=True)
                    actions = actions.cuda(non_blocking=True)
                    if self.train_dataset.action_mean is not None and self.train_dataset.action_std is not None:
                        mean = self.train_dataset.action_mean.to(actions.device)
                        std = self.train_dataset.action_std.to(actions.device)
                        actions = (actions - mean) / (std + 1e-8)

                    loss_val = self.model.loss(actions, conditions)

                    loss_val_epoch.append(loss_val.item())
                self.model.train()
                loss_val = np.mean(loss_val_epoch)
                self.writer.add_scalar("Loss/Val", loss_val, epoch)
                print(f"Validation Loss = {loss_val}")

            lr_scheduler.step()

            if epoch % self.save_model_freq == 0 or epoch == self.epochs:
                self.save_checkpoint(self.model, epoch)

            if epoch % self.log_freq == 0 or epoch == self.epochs:
                if self.use_wandb:
                    if loss_val is not None:
                        wandb.log(
                            {"loss - val": loss_val}, step=epoch, commit=False
                        )
                    wandb.log(
                        {
                            "loss - train": average_loss,
                        },
                        step=epoch,
                        commit=True,
                    )

        self.save_final_model(self.model)
        self.writer.close()
