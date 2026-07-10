import torch.nn as nn


class MaskGenerator(nn.Module):
    def __init__(self, input_dim, num_heads=8, num_layers=4, hidden_dim=256):
        super(MaskGenerator, self).__init__()

        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=input_dim, nhead=num_heads, dim_feedforward=hidden_dim)
            for _ in range(num_layers)
        ])

        self.output_layer = nn.Linear(input_dim, 1)

    def forward(self, x):
        """
        输入:
            x: [batch_size, seq_len, input_dim]
        输出:
            mask_logits: [batch_size, seq_len]
        """
        for layer in self.transformer_layers:
            x = layer(x)

        mask_logits = self.output_layer(x).squeeze(-1)  # [batch_size, seq_len]
        return mask_logits


