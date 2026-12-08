"""Shared PyTorch neural network architectures for Part A (MLP, CNN) and Part C (RNN/LSTM/GRU).

Keeping architectures in a shared module ensures predict.py can instantiate and load
the exact saved weights without duplicating model definitions.
"""

import torch
import torch.nn as nn


class CIFARMLP(nn.Module):
    """Fully-connected MLP for CIFAR-10 (>= 2 hidden layers, outputs raw logits)."""

    def __init__(
        self,
        input_dim: int = 32 * 32 * 3,
        hidden_dims: tuple[int, ...] = (512, 256),
        num_classes: int = 10,
        activation: str = "relu",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        act_cls = nn.ReLU if activation.lower() == "relu" else nn.Sigmoid
        layers: list[nn.Module] = [nn.Flatten()]
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(act_cls())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CIFARCNN(nn.Module):
    """Convolutional Neural Network for CIFAR-10 (>= 2 Conv layers, outputs raw logits).

    Input shape: (B, 3, 32, 32)
    """

    def __init__(
        self,
        num_classes: int = 10,
        channels: tuple[int, int, int] = (32, 64, 128),
        fc_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4 * 4, fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ClimateRNNModel(nn.Module):
    """Sequence model supporting Simple RNN, LSTM, and GRU for temperature forecasting.

    Input shape: (B, seq_len=72, input_size=14)
    Output shape: (B,)
    """

    def __init__(
        self,
        rnn_type: str = "LSTM",
        input_size: int = 14,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        rnn_type_upper = rnn_type.upper()
        eff_dropout = dropout if num_layers > 1 else 0.0
        if rnn_type_upper == "RNN":
            self.rnn = nn.RNN(
                input_size,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=eff_dropout,
            )
        elif rnn_type_upper == "LSTM":
            self.rnn = nn.LSTM(
                input_size,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=eff_dropout,
            )
        elif rnn_type_upper == "GRU":
            self.rnn = nn.GRU(
                input_size,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=eff_dropout,
            )
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)
