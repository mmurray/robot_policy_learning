import os
import time
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import wandb
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from rpl.trainers.base_trainer import BaseTrainer
from rpl.utils.scheduler_utils import CosineAnnealingWarmupRestarts

class ClassificationTrainer(BaseTrainer):
    def __init__(self, batch_size, epochs, learning_rate, weight_decay,
                 first_cycle_steps, warmup_steps, min_lr,
                 task_type='binary', **kwargs):
        super().__init__(**kwargs)
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.first_cycle_steps = first_cycle_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        assert task_type in ['binary', 'multiclass'], f"Unsupported task type: {task_type}"
        self.task_type = task_type

    def forward_pass(self, batch):
        states, actions, intervening_last, labels = [x.cuda() for x in batch]
        cond = {
            'state': states,
            'action': actions,
            'intervening_last': intervening_last
        }
        return self.model.loss(labels, cond), cond, labels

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

        train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0) if self.val_dataset else None

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            start_time = time.time()
            progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}")

            for batch_idx, batch in progress_bar:
                # if epoch == 0 and batch_idx == 0:
                #     print(f"[DEBUG] batch[1] (actions) shape: {batch[1].shape}")
                #     print(f"[DEBUG] batch[0] (states) shape: {batch[0].shape}")
                #     print(f"[DEBUG] batch[2] (intervening_last) shape: {batch[2].shape}")
                #     print(f"[DEBUG] batch[3] (labels) shape: {batch[3].shape}")

                optimizer.zero_grad()
                loss, _, _ = self.forward_pass(batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                progress_bar.set_postfix(loss=loss.item())

            average_loss = total_loss / len(train_loader)
            self.writer.add_scalar("Loss/Train", average_loss, epoch)
            self.writer.add_scalar("Time/Epoch", time.time() - start_time, epoch)
            print(f"Epoch {epoch}: Avg Train Loss = {average_loss:.4f}")

            # === Validation ===
            loss_val, acc, auc = None, None, None
            if val_loader and epoch % self.val_freq == 0:
                self.model.eval()
                val_losses, val_preds, val_labels = [], [], []

                with torch.no_grad():
                    for batch in val_loader:
                        loss, cond, labels = self.forward_pass(batch)
                        logits = self.model(cond)

                        val_losses.append(loss.item())
                        if self.task_type == 'binary':
                            probs = torch.sigmoid(logits)
                            val_preds.extend(probs.cpu().numpy())
                        else:
                            preds = torch.argmax(logits, dim=-1)
                            val_preds.extend(preds.cpu().numpy())

                        val_labels.extend(labels.cpu().numpy())

                loss_val = np.mean(val_losses)
                self.writer.add_scalar("Loss/Val", loss_val, epoch)

                if self.task_type == 'binary':
                    binary_preds = np.array(val_preds) >= 0.5
                    acc = accuracy_score(val_labels, binary_preds)
                    try:
                        auc = roc_auc_score(val_labels, val_preds)
                    except ValueError:
                        auc = float('nan')
                    self.writer.add_scalar("Accuracy/Val", acc, epoch)
                    self.writer.add_scalar("AUC/Val", auc, epoch)
                    print(f"Val Loss = {loss_val:.4f}, Accuracy = {acc:.4f}, AUC = {auc:.4f}")
                else:
                    acc = accuracy_score(val_labels, val_preds)
                    self.writer.add_scalar("Accuracy/Val", acc, epoch)
                    print(f"Val Loss = {loss_val:.4f}, Accuracy = {acc:.4f}")

                if epoch + self.val_freq >= self.epochs:
                    np.save(os.path.join(self.output_dir, "val_preds.npy"), np.array(val_preds))
                    np.save(os.path.join(self.output_dir, "val_labels.npy"), np.array(val_labels))
                    if self.use_wandb:
                        wandb.log({
                            "val_preds": wandb.Histogram(val_preds),
                            "val_labels": wandb.Histogram(val_labels),
                        })

                self.model.train()

            lr_scheduler.step()

            if epoch % self.save_model_freq == 0 or epoch == self.epochs:
                self.save_checkpoint(self.model, epoch)

            if self.use_wandb and (epoch % self.log_freq == 0 or epoch == self.epochs):
                log_data = {"loss - train": average_loss}
                if loss_val is not None:
                    log_data["loss - val"] = loss_val
                if acc is not None:
                    log_data["acc - val"] = acc
                if auc is not None:
                    log_data["auc - val"] = auc
                wandb.log(log_data, step=epoch)

        self.save_final_model(self.model)
        self.writer.close()
