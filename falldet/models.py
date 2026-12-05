"""Classifiers over pose sequences.

``rnn`` / ``lstm`` / ``gru``: one recurrent hidden layer followed by a fully connected
layer and softmax, as in Lin et al. 2021 (Fig. 13, Table 4).
``stacked_lstm`` / ``transformer``: extra baselines from Juraev et al. 2022.
``tcn``: a small dilated temporal convolution network (not in either paper).
Recurrent models also take ``bidirectional: true`` and ``layers: n``.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class TemporalPool(nn.Module):
    """Pooling over observed frames, including a lightweight learned attention."""

    def __init__(self, dim: int, mode: str = "last"):
        super().__init__()
        if mode not in ("last", "mean", "meanmax", "last_meanmax", "attention"):
            raise ValueError(f"Unknown temporal pooling {mode!r}")
        self.mode = mode
        self.out_dim = dim * {"meanmax": 2, "last_meanmax": 3}.get(mode, 1)
        self.score = nn.Linear(dim, 1) if mode == "attention" else None

    def forward(self, x: torch.Tensor, last: torch.Tensor | None = None) -> torch.Tensor:
        last = x[:, -1] if last is None else last
        if self.mode == "last":
            return last
        if self.mode == "mean":
            return x.mean(1)
        if self.mode == "meanmax":
            return torch.cat([x.mean(1), x.amax(1)], -1)
        if self.mode == "last_meanmax":
            return torch.cat([last, x.mean(1), x.amax(1)], -1)
        return (x * self.score(x).softmax(dim=1)).sum(1)


def initialize_recurrent(module: nn.Module) -> None:
    """Xavier input weights, orthogonal recurrent gates, one LSTM forget bias."""
    gates = 4 if isinstance(module, nn.LSTM) else 3 if isinstance(module, nn.GRU) else 1
    for name, parameter in module.named_parameters():
        if name.startswith("weight_ih"):
            nn.init.xavier_uniform_(parameter)
        elif name.startswith("weight_hh"):
            for gate in parameter.chunk(gates, 0):
                nn.init.orthogonal_(gate)
        elif name.startswith("bias"):
            nn.init.zeros_(parameter)
            if gates == 4 and name.startswith("bias_ih"):
                with torch.no_grad():
                    parameter.chunk(4, 0)[1].fill_(1.0)


class ChannelLayerNorm(nn.Module):
    """Normalize channels at each time step, independently of other frames/batches."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ResidualTemporalBlock(nn.Module):
    def __init__(self, in_channels: int, channels: int, kernel: int, dilation: int,
                 dropout: float, norm: str = "layer", causal: bool = False):
        super().__init__()
        if kernel < 1 or kernel % 2 != 1 or norm not in ("batch", "layer"):
            raise ValueError("TCN requires an odd positive kernel and norm=batch|layer")
        if causal and norm != "layer":
            raise ValueError("Causal blocks require per-frame LayerNorm")
        self.causal = causal
        padding = (kernel - 1) * dilation if causal else (kernel // 2) * dilation
        self.conv1 = nn.Conv1d(in_channels, channels, kernel, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=padding, dilation=dilation)
        normalizer = ChannelLayerNorm if norm == "layer" else nn.BatchNorm1d
        self.norm1, self.norm2 = normalizer(channels), normalizer(channels)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Identity() if in_channels == channels else nn.Conv1d(in_channels, channels, 1)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        if self.causal:
            h = h[..., :x.shape[-1]]
        h = self.drop(self.activation(self.norm1(h)))
        h = self.conv2(h)
        if self.causal:
            h = h[..., :x.shape[-1]]
        return self.activation(self.skip(x) + self.drop(self.norm2(h)))


class RecurrentClassifier(nn.Module):
    """One recurrent layer (tanh RNN, LSTM or GRU) whose last hidden state feeds a
    fully connected output layer. Lin et al. tried 64-1024 hidden nodes; 512 was best."""

    CELLS = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(self, in_dim: int, num_classes: int, seq_len: int | None = None,
                 cell: str = "lstm", hidden: int = 512, dropout: float = 0.0,
                 bidirectional: bool = False, layers: int = 1, pooling: str = "last",
                 layer_norm: bool = False, init_weights: bool = False):
        super().__init__()
        self.rnn = self.CELLS[cell](in_dim, hidden, num_layers=layers, batch_first=True,
                                    bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        self.bidirectional = bidirectional
        if init_weights:
            initialize_recurrent(self.rnn)
        self.pool = TemporalPool(hidden * (2 if bidirectional else 1), pooling)
        self.norm = nn.LayerNorm(self.pool.out_dim) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.pool.out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, in_dim)
        out, _ = self.rnn(x)
        if self.bidirectional:  # last step of the forward pass, first step of the backward pass
            half = out.shape[-1] // 2
            last = torch.cat([out[:, -1, :half], out[:, 0, half:]], dim=-1)
        else:
            last = out[:, -1]
        return self.fc(self.dropout(self.norm(self.pool(out, last))))


class TemporalCNN(nn.Module):
    """Stacked dilated 1-D convolutions over time, then average + max pooling."""

    def __init__(self, in_dim: int, num_classes: int, seq_len: int | None = None,
                 channels: int = 64, kernel: int = 5, layers: int = 3, dropout: float = 0.2,
                 residual: bool = False, norm: str = "batch", causal: bool = False):
        super().__init__()
        blocks, prev = [], in_dim
        for i in range(layers):
            if residual:
                blocks.append(ResidualTemporalBlock(prev, channels, kernel, 2 ** i, dropout, norm, causal))
            else:
                if causal or norm != "batch":
                    raise ValueError("causal/norm options require residual=True")
                blocks += [nn.Conv1d(prev, channels, kernel, padding=(kernel // 2) * 2 ** i, dilation=2 ** i),
                           nn.BatchNorm1d(channels), nn.ReLU(), nn.Dropout(dropout)]
            prev = channels
        self.net = nn.Sequential(*blocks)
        self.fc = nn.Linear(channels * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, in_dim)
        h = self.net(x.transpose(1, 2))
        return self.fc(torch.cat([h.mean(-1), h.amax(-1)], dim=-1))


class PoseTransformer(nn.Module):
    """Action-Transformer-style encoder: linear projection of per-frame keypoints,
    a class token plus learned positional embeddings, then an MLP head (Fig. 2).
    Defaults (4 layers, 1 head, d_model 64) give ~0.22M parameters as in Table 6.
    """

    def __init__(self, in_dim: int, num_classes: int, seq_len: int, d_model: int = 64,
                 nhead: int = 1, num_layers: int = 4, dim_ff: int = 256, dropout: float = 0.3,
                 pooling: str = "cls", independent_init: bool = False):
        super().__init__()
        if pooling not in ("cls", "mean", "meanmax"):
            raise ValueError("Transformer pooling must be cls, mean or meanmax")
        self.pooling = pooling
        self.proj = nn.Linear(in_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model)) if pooling == "cls" else None
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len + int(pooling == "cls"), d_model))
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        if independent_init:
            for block in self.encoder.layers:
                for key, parameter in block.named_parameters():
                    if parameter.ndim > 1:
                        nn.init.xavier_uniform_(parameter)
                    elif key.endswith("bias"):
                        nn.init.zeros_(parameter)
                    else:
                        nn.init.ones_(parameter)
        width = d_model * (2 if pooling == "meanmax" else 1)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width, dim_ff), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(dim_ff, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, in_dim)
        x = self.proj(x)
        if self.cls_token is not None:
            x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        if x.shape[1] > self.pos_embed.shape[1]:
            raise ValueError("Input sequence exceeds configured positional embeddings")
        x = x + self.pos_embed[:, :x.shape[1]]
        x = self.encoder(self.dropout(x))
        pooled = (x[:, 0] if self.pooling == "cls" else x.mean(1) if self.pooling == "mean"
                  else torch.cat([x.mean(1), x.amax(1)], -1))
        return self.head(self.norm(pooled))


class PoseLSTM(nn.Module):
    """Stacked LSTMs (32-64-32 units) followed by dense layers (128-64-32-16), Fig. 3.
    Defaults give ~0.061M parameters as in Table 6.
    """

    def __init__(self, in_dim: int, num_classes: int, seq_len: int | None = None,
                 hidden: tuple[int, ...] = (32, 64, 32), dense: tuple[int, ...] = (128, 64, 32, 16),
                 dropout: float = 0.3, residual: bool = False, layer_norm: bool = False,
                 pooling: str = "last", init_weights: bool = False):
        super().__init__()
        self.lstms = nn.ModuleList()
        self.projections, self.norms = nn.ModuleList(), nn.ModuleList()
        self.residual = residual
        prev = in_dim
        for size in hidden:
            self.lstms.append(nn.LSTM(prev, size, batch_first=True))
            if init_weights:
                initialize_recurrent(self.lstms[-1])
            self.projections.append(nn.Linear(prev, size) if residual and prev != size else nn.Identity())
            self.norms.append(nn.LayerNorm(size) if layer_norm else nn.Identity())
            prev = size
        self.dropout = nn.Dropout(dropout)
        self.pool = TemporalPool(prev, pooling)
        prev = self.pool.out_dim
        layers: list[nn.Module] = []
        for size in dense:
            layers += [nn.Linear(prev, size), nn.ReLU(), nn.Dropout(dropout)]
            prev = size
        layers.append(nn.Linear(prev, num_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, in_dim)
        for lstm, projection, norm in zip(self.lstms, self.projections, self.norms):
            h, _ = lstm(x)
            x = self.dropout(norm(h + projection(x) if self.residual else h))
        return self.head(self.pool(x))


MODELS = {"transformer": PoseTransformer, "stacked_lstm": PoseLSTM, "tcn": TemporalCNN}
RECURRENT = ("rnn", "lstm", "gru")


def build_model(name: str, in_dim: int, num_classes: int, seq_len: int, **kwargs) -> nn.Module:
    if name in RECURRENT:
        return RecurrentClassifier(in_dim, num_classes, seq_len, cell=name, **kwargs)
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted([*RECURRENT, *MODELS])}")
    return MODELS[name](in_dim=in_dim, num_classes=num_classes, seq_len=seq_len, **kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild a model from a checkpoint written by ``falldet.train``."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["model_name"], ckpt["in_dim"], len(ckpt["classes"]),
                        ckpt["preprocess"]["seq_len"], **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
