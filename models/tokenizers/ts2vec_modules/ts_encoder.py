"""
Time Series Encoder implementation for TS2Vec.

This module implements the main encoder architecture used in TS2Vec for learning
time series representations. The encoder combines a linear projection layer with
a dilated convolutional network and supports various masking strategies for
robust representation learning.

Key Features:
- Handles missing values in input time series
- Supports multiple masking strategies for training
- Uses dilated convolutions for capturing long-range dependencies
- Includes dropout for regularization

This code file is derived from the work by:
Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022).
TS2Vec: Towards Universal Representation of Time Series.
Proceedings of the AAAI Conference on Artificial Intelligence, 36(8), 8980-8987.
https://doi.org/10.1609/aaai.v36i8.20881

All rights reserved by the original authors.
"""

import torch
from torch import nn
from .conv_module import DilatedConvEncoder
from .utils import generate_continuous_mask, generate_binomial_mask


class TSEncoder(nn.Module):
    """
    Time Series Encoder that transforms input time series into learned representations.

    The encoder consists of three main components:
    1. Input projection layer: Linear transformation of input features
    2. Feature extractor: Dilated convolutional network for temporal feature extraction
    3. Representation dropout: Regularization layer

    The encoder supports various masking strategies during training for robust
    representation learning, including:
    - binomial: Random binary mask
    - continuous: Random continuous segments mask
    - all_true: No masking
    - all_false: Mask everything
    - mask_last: Mask only the last timestep

    Args:
        input_dims (int): Number of input dimensions (features per timestep)
        output_dims (int): Number of output dimensions (size of learned representations)
        hidden_dims (int): Number of hidden dimensions in the network
        depth (int): Number of dilated convolution layers
        mask_mode (str): Default masking strategy during training
    """
    def __init__(self, input_dims, output_dims, hidden_dims=64, depth=10, mask_mode='binomial'):
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hidden_dims = hidden_dims
        self.mask_mode = mask_mode

        # Input projection layer: maps input features to hidden dimensions
        self.input_fc = nn.Linear(input_dims, hidden_dims)

        # Feature extractor: stack of dilated convolutions
        # The network has 'depth' layers with hidden_dims channels,
        # followed by a final layer that projects to output_dims
        self.feature_extractor = DilatedConvEncoder(
            hidden_dims,
            [hidden_dims] * depth + [output_dims],
            kernel_size=3
        )

        # Dropout layer for regularization
        self.repr_dropout = nn.Dropout(p=0.1)

    def forward(self, x, mask=None):
        """
        Forward pass of the encoder.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_length, input_dims)
            mask (str or torch.Tensor, optional): Masking strategy or pre-computed mask

        Returns:
            torch.Tensor: Encoded representations of shape (batch_size, seq_length, output_dims)

        The forward pass consists of the following steps:
        1. Handle missing values (NaN) in input
        2. Project input to hidden dimensions
        3. Generate and apply mask (if training)
        4. Apply convolutional feature extractor
        5. Apply representation dropout
        """
        # Create mask for non-NaN values and zero out NaN positions
        nan_mask = ~x.isnan().any(axis=-1)  # shape: (batch_size, seq_length)
        x[~nan_mask] = 0

        # Project input to hidden dimensions
        x = self.input_fc(x)  # shape: (batch_size, seq_length, hidden_dims)

        # Determine masking strategy
        if mask is None:
            if self.training:
                mask = self.mask_mode
            else:
                mask = 'all_true'

        # Generate mask based on specified strategy
        if mask == 'binomial':
            # Random binary mask
            mask = generate_binomial_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'continuous':
            # Mask random continuous segments
            mask = generate_continuous_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'all_true':
            # No masking
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
        elif mask == 'all_false':
            # Mask everything
            mask = x.new_full((x.size(0), x.size(1)), False, dtype=torch.bool)
        elif mask == 'mask_last':
            # Mask only the last timestep
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
            mask[:, -1] = False

        # Combine with NaN mask and apply
        mask &= nan_mask
        x[~mask] = 0

        # Apply convolutional feature extractor
        # Note: Conv1d expects (batch_size, channels, seq_length)
        x = x.transpose(1, 2)  # shape: (batch_size, hidden_dims, seq_length)
        x = self.repr_dropout(self.feature_extractor(x))  # shape: (batch_size, output_dims, seq_length)
        x = x.transpose(1, 2)  # shape: (batch_size, seq_length, output_dims)

        return x
