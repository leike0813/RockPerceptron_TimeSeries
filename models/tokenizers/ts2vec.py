"""
TS2Vec: Time Series to Vector representation learning model.

This module implements the core neural network architecture of TS2Vec model
as a standard PyTorch module. The model converts time series data into vector
representations through a hierarchical contrasting learning approach.

This implementation focuses purely on the neural network computations,
with all data preparation and training logic moved to the Lightning module.

Reference:
Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022).
TS2Vec: Towards Universal Representation of Time Series.
Proceedings of the AAAI Conference on Artificial Intelligence, 36(8), 8980-8987.
https://doi.org/10.1609/aaai.v36i8.20881
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from typing import Optional, Union, Tuple
from pytorch_framework.utils import (
    remove_prefix,
    add_prefix,
    extract_state_dict_with_prefix,
    deep_copy_state_dict
)

from .ts2vec_modules import TSEncoder


class TS2Vec(L.LightningModule):
    """
    TS2Vec neural network module for time series representation learning.

    This class implements the core neural network architecture of TS2Vec,
    inheriting from torch.nn.Module for standard PyTorch integration.
    """

    def __init__(
            self,
            input_dims: int,
            output_dims: int = 512,
            hidden_dims: int = 64,
            depth: int = 10,
    ):
        """
        Initialize the TS2Vec neural network.

        Args:
            input_dims: Input dimension (1 for univariate time series)
            output_dims: Output representation dimension
            hidden_dims: Hidden dimension of the encoder
            depth: Number of residual blocks in the encoder
            device: Device to use ('cuda' or 'cpu')
        """
        super().__init__()

        # Initialize the encoder network
        self._net = TSEncoder(
            input_dims=input_dims,
            output_dims=output_dims,
            hidden_dims=hidden_dims,
            depth=depth
        )

        # Use Stochastic Weight Averaging for more stable representations
        self.net = torch.optim.swa_utils.AveragedModel(self._net)
        self.net.update_parameters(self._net)

    def forward(
            self,
            x: torch.Tensor,
            mask: Optional[str] = None,
            encoding_window: Optional[Union[str, int]] = None
    ) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, features)
            mask: Optional masking strategy ('binomial', 'continuous', 'all_true',
                'all_false', 'mask_last' or None)
            encoding_window: Optional pooling strategy ('full_series', 'multiscale'
                or an integer for window size)

        Returns:
            Encoded representations as torch.Tensor
        """
        # Get representations from the encoder
        out = self.net(x, mask)

        # Apply different pooling strategies based on encoding_window
        if encoding_window == 'full_series':
            # Global max pooling over the entire time series
            out = F.max_pool1d(
                out.transpose(1, 2),
                kernel_size=out.size(1)
            ).transpose(1, 2)

        elif isinstance(encoding_window, int):
            # Sliding window max pooling
            out = F.max_pool1d(
                out.transpose(1, 2),
                kernel_size=encoding_window,
                stride=1,
                padding=encoding_window // 2
            ).transpose(1, 2)
            if encoding_window % 2 == 0:
                out = out[:, :-1]

        elif encoding_window == 'multiscale':
            # Multi-scale pooling
            p = 0
            reprs = []
            while (1 << p) + 1 < out.size(1):
                t_out = F.max_pool1d(
                    out.transpose(1, 2),
                    kernel_size=(1 << (p + 1)) + 1,
                    stride=1,
                    padding=1 << p
                ).transpose(1, 2)
                reprs.append(t_out)
                p += 1
            out = torch.cat(reprs, dim=-1)

        return out

    def update_swa(self) -> None:
        """
        Update the parameters of the SWA model with current parameters.
        Should be called after each training step.
        """
        self.net.update_parameters(self._net)

    def state_dict(self, destination=None, prefix: str = '', keep_vars: bool = False):
        full_state_dict = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        swa_state_dict = extract_state_dict_with_prefix(full_state_dict, 'net')

        return swa_state_dict

    def load_state_dict(self, state_dict: dict, strict: bool = True, assign: bool = False):
        if hasattr(self, '_net'):
            model_state_dict = deep_copy_state_dict(state_dict)
            model_state_dict.pop('net.n_averaged')
            model_state_dict = add_prefix(remove_prefix(model_state_dict, 'net.module'), '_net')
            state_dict = state_dict.copy()
            state_dict.update(model_state_dict)

        super().load_state_dict(state_dict=state_dict, strict=strict, assign=assign)


class TS2Vec_PassThrough(L.LightningModule):
    def __init__(self, output_dims: int = 512, *args, **kwargs):
        super().__init__()
        self.net = TS2Vec_PassThrough_Net(output_dims=output_dims)
        self._net = TS2Vec_PassThrough_Net(output_dims=output_dims)

    def forward(
            self,
            x: torch.Tensor,
            mask: Optional[str] = None,
            encoding_window: Optional[Union[str, int]] = None
    ) -> torch.Tensor:
        return self.net(x)

    def update_swa(self) -> None:
        pass


class TS2Vec_PassThrough_Net(nn.Module):
    def __init__(self, output_dims: int = 512):
        super().__init__()
        self.output_dims = output_dims
        self.param = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.adaptive_avg_pool1d(x, self.output_dims)
        x_flatten = x.flatten()
        x_flatten[0] = x_flatten[0] + self.param
        return x
