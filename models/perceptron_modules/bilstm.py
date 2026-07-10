"""
BiLSTM implementation for ablation study.
This module provides a BiLSTM-based alternative to the RockPerceptron transformer,
maintaining the same interface for direct replacement in experiments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from typing import Tuple, Optional, Union
import numpy as np


class BiLSTMPerceptron(L.LightningModule):
    """
    Bidirectional LSTM based implementation that matches RockPerceptron's interface.
    Uses BiLSTM layers followed by linear projections to generate the same output format.
    """
    
    def __init__(
            self,
            feature_dim: int = 512,
            output_classes=[5, 8, 5],
            num_encoder_layers: int = 2,
            mlp_ratio: Union[int, float] = 4.,
            dropout: float = 0.1,
            activation: str = "relu",
            use_mask_token: bool = True
    ):
        """
        Initialize BiLSTMPerceptron with parameters matching RockPerceptron's interface.
        
        Args:
            feature_dim: Model dimension (input feature dimension)
            num_encoder_layers: Number of stacked BiLSTM layers
            mlp_ratio: Ratio of MLP hidden layer to feature dimension
            dropout: Dropout rate
            activation: Activation function name (used in final layers)
        """
        super().__init__()
        self.output_classes = output_classes

        # BiLSTM layers
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=int(mlp_ratio * feature_dim / 2),  # Split for bidirectional
            num_layers=num_encoder_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_encoder_layers > 1 else 0
        )

        # Linear layers for output projection
        self.compress_proj = nn.Linear(num_encoder_layers * int(mlp_ratio * feature_dim / 2) * 2, int(feature_dim * mlp_ratio))
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(int(feature_dim * mlp_ratio), sum(self.output_classes))

        # Activation
        self.activation = getattr(F, activation)

        # Learnable mask token (optional)
        self.use_mask_token = use_mask_token
        if self.use_mask_token:
            self.mask_token = nn.Parameter(torch.zeros(feature_dim))
            nn.init.normal_(self.mask_token, std=0.02)  # Initialize with small random values

    def forward(
            self,
            src: torch.Tensor,
            src_key_padding_mask: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass of the BiLSTM model.

        Args:
            src: Input tensor of shape [batch_size, seq_len, feature_dim]
            src_key_padding_mask: Optional mask for padded elements (True indicates padding positions)
            attention_mask: Optional mask for positions to be masked in the sequence
                           (1 indicates valid positions, 0 indicates positions to mask)

        Returns:
            Tuple of three tensors with shapes:
            - [batch_size, 5] (first output)
            - [batch_size, 8] (second output)
            - [batch_size, 5] (third output)
        """
        batch_size, seq_len, feature_dim = src.size()

        # Handle attention_mask (mask tokens in the middle of sequences)
        if attention_mask is not None:
            # Replace masked positions with mask token
            if self.use_mask_token:
                # Use learnable mask token
                mask_expanded = self.mask_token.expand(batch_size, seq_len, feature_dim)
                # attention_mask: 1 for valid positions, 0 for positions to mask
                # We need to expand it to match src dimensions
                attention_mask_expanded = attention_mask.unsqueeze(-1).expand_as(src)
                # Replace masked positions with mask token
                masked_src = torch.where(attention_mask_expanded == 1, src, mask_expanded)
            else:
                # Use zero vector as mask token
                attention_mask_expanded = attention_mask.unsqueeze(-1).expand_as(src)
                masked_src = src * attention_mask_expanded

            # Use the masked version for further processing
            src = masked_src

        # Handle src_key_padding_mask (padding at the end of sequences)
        if src_key_padding_mask is not None:
            # Calculate actual sequence lengths (excluding padding)
            lengths = (~src_key_padding_mask).sum(dim=1).cpu()

            # Sort sequences by length for pack_padded_sequence
            lengths, sort_idx = lengths.sort(descending=True)
            sorted_src = src[sort_idx]

            # Pack sequences
            packed_src = nn.utils.rnn.pack_padded_sequence(
                sorted_src, lengths, batch_first=True, enforce_sorted=True
            )

            src = packed_src
            _, unsort_idx = sort_idx.sort()

        output_seq, (hidden_states, cell_states) = self.lstm(src)
        out = hidden_states.permute(1, 0, 2).reshape(batch_size, -1)  # [batch_size, num_layers * mlp_ratio * feature_dim]
        if src_key_padding_mask is not None:
            out = out[unsort_idx] # change back to original order
        out = self.compress_proj(out) # [batch_size, feature_dim * mlp_ratio]
        out = self.activation(out)
        out = self.dropout(out)

        output = self.out_proj(out)  # [batch_size, sum(output_classes)]

        return output

    def reset_parameters(self) -> None:
        """Reset all parameters of the model."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
            elif isinstance(layer, nn.LSTM):
                for name, param in layer.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
        
        # Reset mask token if using learnable mask
        if self.use_mask_token:
            nn.init.normal_(self.mask_token, std=0.02)
