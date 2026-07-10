import torch
import torch.nn as nn
import lightning as L


class MLPTokenizer(L.LightningModule):
    def __init__(
            self,
            input_dims: int,
            output_dims: int = 512,
            hidden_dims: int = 2048,
    ):
        super().__init__()
        self.linear1 = nn.Linear(input_dims, hidden_dims)
        self.linear2 = nn.Linear(hidden_dims, output_dims)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.act(self.linear1(x))
        x = self.linear2(x)
        return x
