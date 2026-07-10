import torch
import torch.nn as nn
import torch.nn.functional as F


class RockPerceptionModule(nn.Module):
    def __init__(self, dout, num_heads=8, num_layers=6, mlp_ratio=4):
        super(RockPerceptionModule, self).__init__()

        self.special_token = nn.Parameter(torch.zeros(1, 1, dout))

        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=dout, nhead=num_heads, dim_feedforward=dout * mlp_ratio)
            for _ in range(num_layers)
        ])

        self.mlp = nn.Sequential(
            nn.Linear(dout * 3, dout * 3 * mlp_ratio),
            nn.ReLU(),
            nn.Linear(dout * 3 * mlp_ratio, 18),
            nn.ReLU()
        )

    def forward(self, x, mask):
        B, N, dout = x.size()

        special_token = self.special_token.expand(B, -1, -1)

        x = torch.cat((special_token, x), dim=1)

        for layer in self.transformer_layers:
            x = layer(x, src_key_padding_mask=mask)

        special_output = x[:, 0, :]
        sequence_features = x[:, 1:, :]
        max_pooled = torch.max(sequence_features, dim=1).values
        avg_pooled = torch.mean(sequence_features, dim=1)
        combined_features = torch.cat((special_output, max_pooled, avg_pooled), dim=1)

        output_features = self.mlp(combined_features)

        return output_features

