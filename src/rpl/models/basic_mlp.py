import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, model_name, input_dim, output_dim, hidden_dim=128, is_discrete=False, is_binary_classifier=False):
        super().__init__()
        self.model_name = model_name
        self.is_discrete = is_discrete
        self.is_binary_classifier = is_binary_classifier

        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, cond):
        if 'action' in cond:
            x = torch.cat([
                cond['state'], 
                cond['action'], 
                cond['intervening_last'].squeeze(-1)  # or use .view(-1, 1)
            ], dim=-1)
        else:
            x = cond['state']
        return self.model(x).squeeze(-1)  # shape: (B,) or (B, D)

    def loss(self, target, cond):
        prediction = self.forward(cond)
        if self.is_binary_classifier:
            return torch.nn.functional.binary_cross_entropy_with_logits(prediction, target.float())
        elif self.is_discrete:
            return torch.nn.functional.cross_entropy(prediction.view(-1, prediction.size(-1)), target.view(-1).long())
        else:
            return torch.nn.functional.mse_loss(prediction, target.squeeze(-1))
