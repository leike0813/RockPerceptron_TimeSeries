import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from typing import Tuple, Optional, List, Union


class MLPPerceptron(L.LightningModule):
    def __init__(
            self,
            input_dim,
            hidden_dim=1024,
            output_classes=[5, 8, 5],
            num_layers=2,
            dropout=0.1,
            activation='relu',
    ):
        super().__init__()
        assert isinstance(num_layers, int) and num_layers >= 1, 'num_layers must be greater than 0'
        self.activation = getattr(F, activation)
        self.dropout = nn.Dropout(dropout)
        self.output_classes = output_classes

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for i in range(num_layers - 1)
        ])
        self.output_proj = nn.Linear(hidden_dim, sum(output_classes))

    def forward(self, x):
        x = self.input_proj(x)
        x = self.activation(x)
        x = self.dropout(x)
        for layer in self.hidden_layers:
            x = layer(x)
            x = self.activation(x)
            x = self.dropout(x)
        x = self.output_proj(x)
        return x


class MLPPerceptron_PassThrough(L.LightningModule):
    def __init__(self, output_classes=[5, 8, 5], *args, **kwargs):
        super().__init__()
        self.output_classes = output_classes
        self.param = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        if x.size(1) < sum(self.output_classes):
            x = torch.cat([x, torch.zeros(x.size(0), sum(self.output_classes) - x.size(1), device=x.device)], dim=1)
        x = x[:, :sum(self.output_classes)]
        x_flatten = x.flatten()
        x_flatten[0] = x_flatten[0] + self.param
        return x