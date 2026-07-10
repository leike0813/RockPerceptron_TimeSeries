import torch
import torch.nn as nn
import lightning as L
from ..auxiliary_modules.positional_encoding import Time2VecPositionalEncoding, SinCosPositionalEncoding


class RockPerceptron(L.LightningModule):
    def __init__(
        self,
        feature_dim=512,  # TS2Vec output dimension
        output_classes=[5, 8, 5],
        transformer_heads=8,   # Number of attention heads
        transformer_layers=6,  # Number of transformer layers
        mlp_ratio=4.,         # Ratio of MLP hidden layer to feature dimension
        dropout=0.1,          # Dropout rate
        positional_encoding='Time2Vec'
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.output_classes = output_classes
        self.transformer_heads = transformer_heads
        # Special [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, feature_dim))

        if positional_encoding == 'Time2Vec':
            self.positional_encoder = Time2VecPositionalEncoding(feature_dim)
        elif positional_encoding == 'SinCos':
            self.positional_encoder = SinCosPositionalEncoding(feature_dim)
        else:
            self.positional_encoder = nn.Identity()

        # Transformer encoder
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=feature_dim,
                nhead=transformer_heads,
                dim_feedforward=int(feature_dim * mlp_ratio),
                dropout=dropout,
                batch_first=True
            ),
            num_layers=transformer_layers
        )

        # Final MLP for classification
        self.mlp = nn.Sequential(
            nn.Linear(2 * feature_dim, int(2 * feature_dim * mlp_ratio)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(int(2 * feature_dim * mlp_ratio), sum(self.output_classes))  # Output 18 values to be split as (5,8,5)
        )

    def forward(self, x, key_padding_mask=None, attention_mask=None):
        """
        Args:
            x: Input tensor of shape [batch_size, seq_len, input_dims]
            key_padding_mask: Boolean mask for padding tokens [batch_size, seq_len]
            attention_mask: Attention mask (unexpanded vector form) [batch_size, seq_len]
        """
        batch_size = x.size(0)
        batch_len = x.size(1)

        # 1. Positional encoding
        x = self.positional_encoder(x)

        # 2. Prepare input for transformer
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # Update padding mask for CLS token
        merged_mask = None
        if key_padding_mask is not None:
            if attention_mask is not None:
                merged_mask = (~(key_padding_mask | attention_mask)).float()  # [batch_size, seq_len]
            else:
                merged_mask = (~key_padding_mask).float()  # [batch_size, seq_len]
            # Expand mask to match output dimensions
            merged_mask = merged_mask.unsqueeze(-1)  # [batch_size, seq_len, 1]

            cls_padding = torch.zeros(batch_size, 1, device=key_padding_mask.device, dtype=torch.bool)
            key_padding_mask = torch.cat([cls_padding, key_padding_mask], dim=1)

        if attention_mask is not None:
            cls_attention = torch.zeros(batch_size, 1, device=attention_mask.device, dtype=torch.bool)
            attention_mask = torch.cat([cls_attention, attention_mask], dim=1)  # add one column -> [batch_size, seq_len + 1]
            attention_mask = attention_mask.unsqueeze(1).expand(-1, x.size(1), -1) # [batch_size, seq_len + 1, seq_len + 1]
            attention_mask = attention_mask.repeat_interleave(self.transformer_heads, dim=0) # [batch_size * num_heads, seq_len + 1, seq_len + 1]

        # 3. Pass through transformer
        transformer_output = self.encoder(
            x,
            mask=attention_mask,
            src_key_padding_mask=key_padding_mask
        )

        # 4. Get CLS token output and pass through MLP
        cls_output = transformer_output[:, 0]  # Get CLS token representations [batch_size, feature_dim]
        sequence_output = transformer_output[:, 1:]  # [batch_size, seq_len, feature_dim]

        valid_counts = torch.ones(batch_size, 1, device=sequence_output.device) * batch_len
        if merged_mask is not None:
            valid_counts = valid_counts - (1 - merged_mask).sum(dim=1)
            global_avg = (sequence_output * merged_mask).sum(dim=1) / valid_counts
        else:
            global_avg = sequence_output.sum(dim=1) / valid_counts

        cat_output = torch.cat([cls_output, global_avg], dim=1)
        mlp_output = self.mlp(cat_output)  # [batch_size, sum(output_classes)]

        return mlp_output


class RockPerceptron_PassThrough(L.LightningModule):
    def __init__(self, output_classes=[5, 8, 5], *args, **kwargs):
        super().__init__()
        self.output_classes = output_classes
        self.param = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, key_padding_mask=None, attention_mask=None):
        x = nn.functional.adaptive_avg_pool1d(x, 1)
        x = x.squeeze(-1)
        x = nn.functional.adaptive_avg_pool1d(x, sum(self.output_classes))
        x_flatten = x.flatten()
        x_flatten[0] = x_flatten[0] + self.param
        return x