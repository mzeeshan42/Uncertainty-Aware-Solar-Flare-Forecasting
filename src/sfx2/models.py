"""LSTM baseline (Phase 2, close to Liu et al. 2019's reduced feature setup) and the
small transformer encoder (Phase 3, the novel model). Both take (batch, seq_len,
n_features) and return a logit per window.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class LSTMBaseline(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1]).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TinyFlareTransformer(nn.Module):
    """CPU-feasible by design: short sequence length, <=4 layers, d_model <=64."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        seq_len: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model <= 64 and n_layers <= 4, "keep the transformer CPU-feasible"
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.input_proj(x))
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.head(pooled).squeeze(-1)

    def mc_dropout_predict(self, x: torch.Tensor, n_samples: int = 20) -> torch.Tensor:
        """MC-dropout forward passes (kept as the Phase 3 fallback uncertainty method if
        split conformal proves awkward for the probability output)."""
        self.train()  # keep dropout active
        with torch.no_grad():
            logits = torch.stack([torch.sigmoid(self(x)) for _ in range(n_samples)], dim=0)
        self.eval()
        return logits  # (n_samples, batch)
