"""
Convolutional modules for TS2Vec implementation.

This module implements the dilated convolutional encoder architecture used in TS2Vec.
It consists of three main components:
1. SamePadConv: 1D convolution with same padding
2. ConvBlock: Residual block with two convolutions and GELU activation
3. DilatedConvEncoder: Main encoder architecture with increasing dilation rates

Mathematical Background:
- Dilated Convolutions: Expand receptive field exponentially without loss of resolution
  * Receptive field size = (kernel_size - 1) * dilation + 1
  * Effective coverage grows as O(2^n) with network depth
- Residual Connections: Enable deep architectures by addressing vanishing gradients
  * y = F(x) + x, where F is the convolution block
- GELU Activation: Smooth approximation combining properties of ReLU and dropout
  * GELU(x) = x * Φ(x), where Φ is the cumulative distribution of N(0,1)

Architecture Details:
- Input shape: (batch_size, channels, sequence_length)
- Each layer doubles the dilation rate: 1 -> 2 -> 4 -> 8 -> ...
- Sequence length is preserved through careful padding
- Channel dimensions are controlled by the channels parameter

This code file is derived from the work by:
Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022).
TS2Vec: Towards Universal Representation of Time Series.
Proceedings of the AAAI Conference on Artificial Intelligence, 36(8), 8980-8987.
https://doi.org/10.1609/aaai.v36i8.20881

All rights reserved by the original authors.
"""

from torch import nn
import torch.nn.functional as F
from typing import List, Optional


class SamePadConv(nn.Module):
    """
    1D convolution with padding to maintain the same sequence length.

    This layer ensures that the output sequence has the same length as the input
    sequence by calculating the appropriate padding based on kernel size and dilation.
    If the receptive field is even, it removes one element from the end to maintain
    the correct sequence length.

    Mathematical Details:
    - Input length: L
    - Kernel size: K
    - Dilation: D
    - Padding: P = ((K-1)*D)//2
    - Output length: L' = L - 1 + K - 2P

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Size of the convolving kernel
        dilation (int, optional): Dilation rate of the convolution. Defaults to 1.
        groups (int, optional): Number of blocked connections. Defaults to 1.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int = 1, groups: int = 1):
        super().__init__()
        # Calculate receptive field size
        self.receptive_field = (kernel_size - 1) * dilation + 1
        # Calculate padding to maintain sequence length
        padding = self.receptive_field // 2

        # Create the convolution layer
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups
        )

        # Flag to remove extra element for even receptive fields
        self.remove = 1 if self.receptive_field % 2 == 0 else 0

    def forward(self, x):
        """
        Forward pass through the convolution layer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, sequence_length)

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, sequence_length)

        Note:
            The output sequence length is guaranteed to match the input sequence length
            through appropriate padding and potential removal of the last element.
        """
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, :-self.remove]  # Remove last element if needed
        return out


class ConvBlock(nn.Module):
    """
    Residual convolutional block with GELU activation.

    This block consists of:
    1. First convolution with GELU activation
    2. Second convolution with GELU activation
    3. Residual connection with optional projection

    The block maintains sequence length through SamePadConv layers.

    Architecture:
                    [Input]
                        |
                    GELU
                        |
                    Conv1D
                        |
                    GELU
                        |
                    Conv1D
                        |
        [Residual] -->+---> [Output]

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Size of the convolving kernel
        dilation (int): Dilation rate of the convolutions
        final (bool, optional): Whether this is the final block. Defaults to False.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int, final: bool = False):
        super().__init__()
        # Two same-padding convolutions with the same dilation
        self.conv1 = SamePadConv(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = SamePadConv(out_channels, out_channels, kernel_size, dilation=dilation)

        # Projection layer for residual connection if dimensions don't match
        # or if this is the final block
        self.projector = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels or final else None

    def forward(self, x):
        """
        Forward pass through the convolutional block.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, sequence_length)

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, sequence_length)

        Note:
            The residual connection ensures gradient flow and enables training of
            deep networks. The GELU activation provides non-linearity with smooth
            derivatives and implicit regularization.
        """
        # Save residual connection
        residual = x if self.projector is None else self.projector(x)

        # Apply convolutions with GELU activations
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)

        # Add residual connection
        return x + residual


class DilatedConvEncoder(nn.Module):
    """
    Dilated convolutional encoder with increasing dilation rates.

    This encoder consists of a sequence of ConvBlocks with exponentially
    increasing dilation rates (1, 2, 4, 8, ...). This allows the network
    to capture dependencies at different time scales efficiently.

    The architecture is similar to WaveNet but uses GELU activation
    and includes residual connections.

    Architecture Example (with 4 layers):
    Layer 1: dilation=1, receptive field=K
    Layer 2: dilation=2, receptive field=2K-1
    Layer 3: dilation=4, receptive field=4K-3
    Layer 4: dilation=8, receptive field=8K-7

    Where K is the kernel size. The total receptive field grows exponentially
    while the number of parameters grows linearly.

    Args:
        in_channels (int): Number of input channels
        channels (List[int]): List of channel numbers for each layer
        kernel_size (int): Size of the convolving kernel
    """
    def __init__(self, in_channels: int, channels: List[int], kernel_size: int):
        super().__init__()

        # Create a sequence of ConvBlocks with increasing dilation
        self.net = nn.Sequential(*[
            ConvBlock(
                channels[i - 1] if i > 0 else in_channels,  # Input channels
                channels[i],                                # Output channels
                kernel_size=kernel_size,
                dilation=2 ** i,                           # Exponentially increasing dilation
                final=(i == len(channels) - 1)             # Flag for final block
            )
            for i in range(len(channels))
        ])

    def forward(self, x):
        """
        Forward pass through the encoder.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, sequence_length)

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, channels[-1], sequence_length)

        Note:
            The sequence length is preserved throughout the network, while the
            effective receptive field grows exponentially with network depth.
            This enables efficient modeling of both short-term and long-term
            dependencies in the input sequence.
        """
        return self.net(x)
