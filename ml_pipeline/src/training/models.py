"""Sequence classification architectures for normalized ISL landmark windows.

No CNN is assumed for landmark-based inputs: both LSTM (baseline) and GRU
(comparison alternative) operate directly on temporal sequences `(B, T, 217)`.
"""

from __future__ import annotations

import torch
from torch import nn

from src.landmarks.schema import FEATURE_DIM


def _masked_pool(
    outputs: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Concatenate masked temporal mean and last valid frame hidden state."""
    batch_size, seq_len, hidden = outputs.shape
    if valid_mask is None:
        mean_pool = outputs.mean(dim=1)
        last_pool = outputs[:, -1, :]
        return torch.cat([mean_pool, last_pool], dim=-1)

    mask = valid_mask.bool()
    if mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"valid_mask must have shape {(batch_size, seq_len)}, got {tuple(mask.shape)}"
        )
    weights = mask.unsqueeze(-1).to(outputs.dtype)
    denom = weights.sum(dim=1).clamp_min(1.0)
    mean_pool = (outputs * weights).sum(dim=1) / denom

    # Index of last True position per sequence (clamped to 0 if all False)
    lengths = mask.long().sum(dim=1)
    last_idx = (lengths - 1).clamp_min(0)
    batch_indices = torch.arange(batch_size, device=outputs.device)
    last_pool = outputs[batch_indices, last_idx, :]
    return torch.cat([mean_pool, last_pool], dim=-1)


class _BaseLandmarkRNN(nn.Module):
    def __init__(
        self,
        cell_type: str,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        rnn_dropout = dropout if num_layers > 1 else 0.0
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=bidirectional,
        )

        rnn_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(rnn_out_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw class logits `(B, num_classes)` for sequences `(B, T, input_dim)`."""
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input tensor shape (B, T, {self.input_dim}), got {tuple(x.shape)}"
            )
        projected = self.input_proj(x)
        rnn_out, _ = self.rnn(projected)
        pooled = _masked_pool(rnn_out, valid_mask)
        return self.classifier(pooled)


class LandmarkLSTMClassifier(_BaseLandmarkRNN):
    """Initial baseline: LSTM sequence classifier over landmark windows."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        num_classes: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__(
            cell_type="lstm",
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )


class LandmarkGRUClassifier(_BaseLandmarkRNN):
    """Comparison alternative: GRU sequence classifier over landmark windows."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        num_classes: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__(
            cell_type="gru",
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )


class LandmarkTransformerClassifier(nn.Module):
    """Lightweight Transformer encoder alternative over landmark sequences (B, T, 217)."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        num_classes: int = 2,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_heads: int = 4,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        # Ensure hidden_dim is cleanly divisible by num_heads
        if hidden_dim % num_heads != 0:
            hidden_dim = ((hidden_dim + num_heads - 1) // num_heads) * num_heads

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, hidden_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input tensor shape (B, T, {self.input_dim}), got {tuple(x.shape)}"
            )
        seq_len = x.shape[1]
        if seq_len > self.pos_embedding.shape[1]:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_len={self.pos_embedding.shape[1]}."
            )
        h = self.input_proj(x) + self.pos_embedding[:, :seq_len, :]
        key_padding_mask = ~valid_mask.bool() if valid_mask is not None else None
        encoded = self.encoder(h, src_key_padding_mask=key_padding_mask)
        pooled = _masked_pool(encoded, valid_mask)
        return self.classifier(pooled)


def build_model(
    architecture: str,
    input_dim: int,
    num_classes: int,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    bidirectional: bool = True,
) -> nn.Module:
    """Instantiate a supported sequence classifier by architecture name."""
    arch = architecture.strip().lower()
    if arch == "lstm":
        return LandmarkLSTMClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )
    if arch == "gru":
        return LandmarkGRUClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )
    if arch == "transformer":
        return LandmarkTransformerClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    raise ValueError(
        f"Unsupported architecture {architecture!r}. Supported: 'lstm', 'gru', 'transformer'."
    )
