import logging
import torch
import torch.nn as nn

log = logging.getLogger(__name__)

class TemporalTransformerClassifier(nn.Module):
    def __init__(self, model_name, state_dim, action_dim, state_seq_len, action_seq_len,
                 hidden_dim=128, num_layers=2, num_heads=4, dropout=0.1, network_path=None, device="cuda:0",):
        super().__init__()
        self.device = device
        self.model_name = model_name
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_seq_len = action_seq_len

        self.state_embed = nn.Linear(state_dim, hidden_dim)
        self.pos_embed_state = nn.Parameter(torch.randn(1, state_seq_len, hidden_dim))

        if action_seq_len > 0:
            self.action_embed = nn.Linear(action_dim, hidden_dim)
            self.pos_embed_action = nn.Parameter(torch.randn(1, action_seq_len, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        if action_seq_len > 0:
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
        
        if network_path is not None:
            checkpoint = torch.load(
                network_path,
                map_location=self.device,
                weights_only=True,
            )
            self.load_state_dict(
                checkpoint["model"],
                strict=False,
            )
            log.info("Loaded transformer from %s", network_path)

    def forward(self, cond):
        state_seq = cond['state']   # (B, T_s, state_dim)
        assert state_seq.ndim == 3 and state_seq.shape[-1] == self.state_dim

        state_tokens = self.state_embed(state_seq) + self.pos_embed_state[:, :state_seq.shape[1], :]
        state_encoded = self.encoder(state_tokens)
        state_repr = state_encoded.mean(dim=1)

        if self.action_seq_len > 0:
            action_seq = cond['action']  # (B, T_a, action_dim)
            assert action_seq.ndim == 3 and action_seq.shape[-1] == self.action_dim

            action_tokens = self.action_embed(action_seq) + self.pos_embed_action[:, :action_seq.shape[1], :]
            action_encoded = self.encoder(action_tokens)
            action_repr = action_encoded.mean(dim=1)

            x = torch.cat([state_repr, action_repr], dim=-1)
        else:
            x = state_repr

        return self.head(x).squeeze(-1)

    def loss(self, labels, cond):
        logits = self.forward(cond)
        return nn.functional.binary_cross_entropy_with_logits(logits, labels)
