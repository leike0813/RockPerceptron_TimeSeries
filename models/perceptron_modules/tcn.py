"""
TCN (Temporal Convolutional Network) implementation for ablation study.
This module provides a TCN-based alternative to the RockPerceptron transformer,
maintaining the same interface for direct replacement in experiments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from typing import Tuple, Optional, List, Union


class TemporalBlock(nn.Module):
    """
    Single temporal block for TCN, composed of:
    1. Dilated convolution
    2. Normalization
    3. Activation
    4. Dropout
    5. Residual connection
    """
    def __init__(
            self,
            n_inputs: int,
            n_outputs: int,
            kernel_size: int,
            stride: int,
            dilation: int,
            padding: int,
            dropout: float = 0.2,
            activation: str = "relu"
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                              stride=stride, padding=padding, dilation=dilation)
        self.norm1 = nn.LayerNorm(n_outputs)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                              stride=stride, padding=padding, dilation=dilation)
        self.norm2 = nn.LayerNorm(n_outputs)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = getattr(F, activation)

        # Residual connection if dimensions differ
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.init_weights()

    def init_weights(self):
        """Initialize the weights using Xavier initialization."""
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through temporal block.

        Args:
            x: Input tensor of shape [batch_size, channels, seq_len]
            mask: Optional mask for valid positions (1 for valid, 0 for padding)

        Returns:
            Output tensor of shape [batch_size, channels, seq_len]
        """
        # First convolution block
        out = self.conv1(x).transpose(1, 2) # [batch_size, seq_len, channels]

        # Apply mask after convolution if provided
        if mask is not None:
            out = out * mask

        out = self.activation(self.norm1(out).transpose(1, 2)) # [batch_size, channels, seq_len]
        out = self.dropout1(out)

        # Second convolution block
        out = self.conv2(out).transpose(1, 2) # [batch_size, seq_len, channels]

        # Apply mask after convolution if provided
        if mask is not None:
            out = out * mask

        out = self.activation(self.norm2(out).transpose(1, 2)) # [batch_size, channels, seq_len]
        out = self.dropout2(out)

        # Residual connection
        res = x if self.downsample is None else self.downsample(x)

        # Apply mask to residual if provided
        if mask is not None and self.downsample is not None:
            res = res * mask.transpose(1, 2)

        return out + res


class DSC_TemporalBlock(nn.Module):
    """
    Single temporal block for TCN, composed of:
    1. Dilated convolution
    2. Normalization
    3. Activation
    4. Dropout
    5. Residual connection
    """
    def __init__(
            self,
            n_inputs: int,
            n_outputs: int,
            kernel_size: int,
            stride: int,
            dilation: int,
            padding: int,
            dropout: float = 0.2,
            activation: str = "relu"
    ):
        super().__init__()
        self.dwconv1 = nn.Conv1d(n_inputs, n_inputs, kernel_size,
                              stride=stride, padding=padding, dilation=dilation, groups=n_inputs)
        self.pwconv1 = nn.Linear(n_inputs, n_outputs)
        self.norm1 = nn.LayerNorm(n_outputs)
        self.dropout1 = nn.Dropout(dropout)

        self.dwconv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                              stride=stride, padding=padding, dilation=dilation, groups=n_outputs)
        self.pwconv2 = nn.Linear(n_outputs, n_outputs)
        self.norm2 = nn.LayerNorm(n_outputs)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = getattr(F, activation)

        # Residual connection if dimensions differ
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.init_weights()

    def init_weights(self):
        """Initialize the weights using Xavier initialization."""
        self.dwconv1.weight.data.normal_(0, 0.01)
        self.dwconv2.weight.data.normal_(0, 0.01)
        self.pwconv1.weight.data.normal_(0, 0.01)
        self.pwconv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through temporal block.

        Args:
            x: Input tensor of shape [batch_size, channels, seq_len]
            mask: Optional mask for valid positions (1 for valid, 0 for padding)

        Returns:
            Output tensor of shape [batch_size, channels, seq_len]
        """
        # First convolution block
        out = self.dwconv1(x)
        out = self.pwconv1(out.transpose(1, 2)) # [batch_size, seq_len, channels]

        # Apply mask after convolution if provided
        if mask is not None:
            out = out * mask

        out = self.activation(self.norm1(out).transpose(1, 2)) # [batch_size, channels, seq_len]
        out = self.dropout1(out)

        # Second convolution block
        out = self.dwconv2(out)
        out = self.pwconv2(out.transpose(1, 2)) # [batch_size, seq_len, channels]

        # Apply mask after convolution if provided
        if mask is not None:
            out = out * mask

        out = self.activation(self.norm2(out).transpose(1, 2)) # [batch_size, channels, seq_len]
        out = self.dropout2(out)

        # Residual connection
        res = x if self.downsample is None else self.downsample(x)

        # Apply mask to residual if provided
        if mask is not None and self.downsample is not None:
            res = res * mask.transpose(1, 2)

        return out + res


class TCNPerceptron(L.LightningModule):
    """
    TCN based implementation that matches RockPerceptron's interface.
    Uses temporal convolutions with increasing dilation rates to process
    the time series data.
    """

    def __init__(
            self,
            feature_dim: int = 512,
            output_classes=[5, 8, 5],
            num_encoder_layers: int = 6,
            mlp_ratio: Union[int, float] = 4.,
            dropout: float = 0.1,
            activation: str = "relu",
            kernel_size: int = 3,
            use_dsconv: bool = False
    ):
        """
        Initialize TCNPerceptron with parameters matching RockPerceptron's interface.

        Args:
            feature_dim: Model dimension (input feature dimension)
            num_encoder_layers: Number of temporal blocks (determines receptive field)
            mlp_ratio: Ratio of MLP hidden layer to feature dimension
            dropout: Dropout rate
            activation: Activation function name
            kernel_size: Size of the convolutional kernel
            use_dsconv: Whether to use depthwise separable convolutions
        """
        super().__init__()
        self.output_classes = output_classes
        conv_block = DSC_TemporalBlock if use_dsconv else TemporalBlock

        # Calculate appropriate dilation rates
        self.dilations = [2 ** i for i in range(num_encoder_layers)]

        # Calculate padding for each layer to maintain sequence length
        # For each conv layer: padding = (kernel_size - 1) * dilation // 2
        # We use this formula because we want same padding without causal constraint

        # Create temporal blocks with increasing dilation
        self.temporal_blocks = nn.ModuleList([
            conv_block(
                n_inputs=feature_dim,
                n_outputs=feature_dim,
                kernel_size=kernel_size,
                stride=1,
                dilation=dilation,
                padding=(kernel_size - 1) * dilation // 2,  # Changed to symmetric padding
                dropout=dropout,
                activation=activation
            ) for i, dilation in enumerate(self.dilations)
        ])

        # Projection for feature dimension expansion
        self.expand_proj = nn.Linear(feature_dim, int(feature_dim * mlp_ratio))

        # Final projection layer for classification
        self.out_proj = nn.Linear(int(feature_dim * mlp_ratio), sum(self.output_classes)) # Output 18 values to be split as (5,8,5)

        self.dropout = nn.Dropout(dropout)
        self.activation = getattr(F, activation)

        # Calculate receptive field
        self.receptive_field = 1
        for dilation in self.dilations:
            self.receptive_field += (kernel_size - 1) * dilation

    def forward(
            self,
            src: torch.Tensor,
            src_key_padding_mask: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass of the TCN model.

        Args:
            src: Input tensor of shape [batch_size, seq_len, feature_dim]
            src_key_padding_mask: Optional mask for padded elements (True indicates padding positions)
            attention_mask: Not used in TCN but kept for interface compatibility

        Returns:
            Tuple of three tensors with shapes:
            - [batch_size, 5] (first output)
            - [batch_size, 8] (second output)
            - [batch_size, 5] (third output)
        """
        # Convert to TCN format [batch_size, feature_dim, seq_len]
        x = src.transpose(1, 2)

        # Create mask for valid positions if padding mask is provided
        mask = None
        if src_key_padding_mask is not None:
            # Create a mask where 1 = valid position, 0 = padding position
            # src_key_padding_mask has True for padding positions
            if attention_mask is not None:
                mask = (~(src_key_padding_mask | attention_mask)).float()  # [batch_size, seq_len]
            else:
                mask = (~src_key_padding_mask).float()  # [batch_size, seq_len]
            # Expand mask to match convolution output dimensions
            mask = mask.unsqueeze(-1)  # [batch_size, seq_len, 1]

        # Apply temporal blocks with masking
        for temporal_block in self.temporal_blocks:
            x = temporal_block(x, mask)

        # Project back to d_model dimension
        x = x.transpose(1, 2)  # [batch_size, seq_len, feature_dim]
        x = self.expand_proj(x)  # [batch_size, seq_len, feature_dim * mlp_ratio]
        x = self.activation(x)
        x = self.dropout(x)

        # Apply mask if provided
        if mask is not None:
            x = x * mask

            # Masked average pooling
            # Sum all valid elements and divide by count of valid elements
            sum_pooled = x.sum(dim=1)  # [batch_size, feature_dim * mlp_ratio]
            valid_counts = mask.sum(dim=1).clamp(min=1)  # Avoid division by zero [batch_size, 1]
            pooled = sum_pooled / valid_counts
        else:
            # Simple average pooling if no mask
            pooled = x.mean(dim=1)  # [batch_size, feature_dim * mlp_ratio]

        # Generate three outputs matching RockPerceptron's format
        output = self.out_proj(pooled)  # [batch_size, sum(output_classes)]

        return output

