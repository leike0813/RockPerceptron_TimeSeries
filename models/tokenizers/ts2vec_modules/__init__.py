"""
TS2Vec modules package.

This package implements the core components of TS2Vec (Time Series to Vector),
a framework for learning universal time series representations through
hierarchical contrastive learning.

Components:
- TSEncoder: Main encoder architecture for time series representation learning
- DilatedConvEncoder: Dilated convolutional network for temporal feature extraction
- Losses: Hierarchical contrastive learning loss functions
- Utils: Helper functions for data processing and model initialization

This implementation is based on the paper:
Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022).
TS2Vec: Towards Universal Representation of Time Series.
Proceedings of the AAAI Conference on Artificial Intelligence, 36(8), 8980-8987.
https://doi.org/10.1609/aaai.v36i8.20881

All rights reserved by the original authors.
"""

from .ts_encoder import TSEncoder
from .conv_module import DilatedConvEncoder, ConvBlock, SamePadConv
from .losses import hierarchical_contrastive_loss
from .utils import (
    generate_continuous_mask,
    generate_binomial_mask,
    torch_pad_nan,
    take_per_row,
    split_with_nan,
    centerize_vary_length_series,
    init_dl_program
)

__all__ = [
    'TSEncoder',
    'DilatedConvEncoder',
    'ConvBlock',
    'SamePadConv',
    'hierarchical_contrastive_loss',
    'generate_continuous_mask',
    'generate_binomial_mask',
    'torch_pad_nan',
    'take_per_row',
    'split_with_nan',
    'centerize_vary_length_series',
    'init_dl_program'
]
