"""
Utility functions for TS2Vec implementation.

This module provides various utility functions for time series data processing,
masking generation, data augmentation, and PyTorch initialization. These utilities
support the core functionality of TS2Vec by handling common tasks such as:

Key Functions:
- Mask Generation: Create masks for contrastive learning (continuous and binomial)
- Data Processing: Handle variable-length series, NaN padding, and data augmentation
- PyTorch Setup: Initialize deep learning environment with reproducible settings
- File Operations: Save and load model states and variables

Implementation Notes:
- All numerical operations support both numpy arrays and PyTorch tensors
- Functions are designed to handle NaN values in time series data
- Random operations can be made deterministic through seed setting

This code file is derived from the work by:
Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022).
TS2Vec: Towards Universal Representation of Time Series.
Proceedings of the AAAI Conference on Artificial Intelligence, 36(8), 8980-8987.
https://doi.org/10.1609/aaai.v36i8.20881

All rights reserved by the original authors.
"""

import os
import numpy as np
import pickle
import torch
import random
from datetime import datetime
from typing import Any, List, Optional, Union, Tuple
from torch import Tensor


def generate_continuous_mask(B: int, T: int, n: Union[int, float] = 5, l: Union[int, float] = 0.1) -> torch.Tensor:
    """
    Generate continuous boolean masks for masking segments in time series.

    Args:
        B: Batch size
        T: Sequence length
        n: Number of masked segments (if float, interpreted as fraction of T)
        l: Length of each masked segment (if float, interpreted as fraction of T)

    Returns:
        Boolean tensor of shape (B, T) where False indicates masked positions
    """
    res = torch.full((B, T), True, dtype=torch.bool)
    if isinstance(n, float):
        n = int(n * T)
    n = max(min(n, T // 2), 1)  # Ensure n is between 1 and T//2

    if isinstance(l, float):
        l = int(l * T)
    l = max(l, 1)  # Ensure minimum length of 1

    # Generate n random segments of length l for each sequence in batch
    for i in range(B):
        for _ in range(n):
            t = np.random.randint(T - l + 1)
            res[i, t:t + l] = False
    return res


def generate_binomial_mask(B: int, T: int, p: float = 0.5) -> torch.Tensor:
    """
    Generate random boolean masks using binomial distribution.

    Args:
        B: Batch size
        T: Sequence length
        p: Probability of each position being True

    Returns:
        Boolean tensor of shape (B, T)
    """
    return torch.from_numpy(np.random.binomial(1, p, size=(B, T))).to(torch.bool)


def pkl_save(name: str, var: Any) -> None:
    """
    Save variable to pickle file.

    Args:
        name: File path to save to
        var: Variable to save
    """
    with open(name, 'wb') as f:
        pickle.dump(var, f)


def pkl_load(name: str) -> Any:
    """
    Load variable from pickle file.

    Args:
        name: File path to load from

    Returns:
        Loaded variable
    """
    with open(name, 'rb') as f:
        return pickle.load(f)


def torch_pad_nan(arr: torch.Tensor, left: int = 0, right: int = 0, dim: int = 0) -> torch.Tensor:
    """
    Pad tensor with NaN values along specified dimension.

    Args:
        arr: Input tensor
        left: Number of NaN values to pad on the left
        right: Number of NaN values to pad on the right
        dim: Dimension along which to pad

    Returns:
        Padded tensor
    """
    if left > 0:
        padshape = list(arr.shape)
        padshape[dim] = left
        arr = torch.cat((torch.full(padshape, np.nan), arr), dim=dim)
    if right > 0:
        padshape = list(arr.shape)
        padshape[dim] = right
        arr = torch.cat((arr, torch.full(padshape, np.nan)), dim=dim)
    return arr


def pad_nan_to_target(array: np.ndarray, target_length: int, axis: int = 0, both_side: bool = False) -> np.ndarray:
    """
    Pad numpy array with NaN values to reach target length.

    Args:
        array: Input array (must be float dtype)
        target_length: Desired length after padding
        axis: Axis along which to pad
        both_side: If True, pad both sides equally; if False, pad only right side

    Returns:
        Padded array
    """
    assert array.dtype in [np.float16, np.float32, np.float64]
    pad_size = target_length - array.shape[axis]
    if pad_size <= 0:
        return array

    npad = [(0, 0)] * array.ndim
    if both_side:
        npad[axis] = (pad_size // 2, pad_size - pad_size // 2)
    else:
        npad[axis] = (0, pad_size)
    return np.pad(array, pad_width=npad, mode='constant', constant_values=np.nan)


def split_with_nan(x: np.ndarray, sections: int, axis: int = 0) -> List[np.ndarray]:
    """
    Split array into sections and pad with NaN to maintain equal length.

    Args:
        x: Input array (must be float dtype)
        sections: Number of sections to split into
        axis: Axis along which to split

    Returns:
        List of padded arrays
    """
    assert x.dtype in [np.float16, np.float32, np.float64]
    arrs = np.array_split(x, sections, axis=axis)
    target_length = arrs[0].shape[axis]
    for i in range(len(arrs)):
        arrs[i] = pad_nan_to_target(arrs[i], target_length, axis=axis)
    return arrs


def take_per_row(A: torch.Tensor, indx: torch.Tensor, num_elem: int) -> torch.Tensor:
    """
    Take num_elem elements from each row of A starting at indices specified by indx.

    Args:
        A: Input tensor
        indx: Starting indices for each row
        num_elem: Number of elements to take

    Returns:
        Tensor containing selected elements
    """
    all_indx = indx[:, None] + np.arange(num_elem)
    return A[torch.arange(all_indx.shape[0])[:, None], all_indx]


def centerize_vary_length_series(x: np.ndarray) -> np.ndarray:
    """
    Center varying length series by shifting non-NaN values.

    This function finds the first and last non-NaN values in each sequence
    and centers them within the available space. This is particularly useful
    for handling variable-length time series that have been padded with NaN.

    Args:
        x: Input array with NaN-padded sequences

    Returns:
        Centered array where each sequence's non-NaN values are centered
    """
    prefix_zeros = np.argmax(~np.isnan(x).all(axis=-1), axis=1)
    suffix_zeros = np.argmax(~np.isnan(x[:, ::-1]).all(axis=-1), axis=1)
    offset = (prefix_zeros + suffix_zeros) // 2 - prefix_zeros
    rows, column_indices = np.ogrid[:x.shape[0], :x.shape[1]]
    offset[offset < 0] += x.shape[1]
    column_indices = column_indices - offset[:, np.newaxis]
    return x[rows, column_indices]


def data_dropout(arr: np.ndarray, p: float) -> np.ndarray:
    """
    Randomly replace elements with NaN for data augmentation.

    This function implements a form of data augmentation by randomly masking
    elements in the input array. This helps in training models that are robust
    to missing values.

    Args:
        arr: Input array
        p: Probability of dropping each element

    Returns:
        Array with randomly dropped elements (replaced by NaN)
    """
    B, T = arr.shape[0], arr.shape[1]
    mask = np.full(B * T, False, dtype=np.bool)
    ele_sel = np.random.choice(
        B * T,
        size=int(B * T * p),
        replace=False
    )
    mask[ele_sel] = True
    res = arr.copy()
    res[mask.reshape(B, T)] = np.nan
    return res


def name_with_datetime(prefix: str = 'default') -> str:
    """
    Generate a string with current datetime appended to prefix.

    Args:
        prefix: String to prepend to datetime

    Returns:
        String in format: prefix_YYYYMMDD_HHMMSS
    """
    now = datetime.now()
    return prefix + '_' + now.strftime("%Y%m%d_%H%M%S")


def init_dl_program(
        device_name: Union[str, int, List[Union[str, int]]],
        seed: Optional[int] = None,
        use_cudnn: bool = True,
        deterministic: bool = False,
        benchmark: bool = False,
        use_tf32: bool = False,
        max_threads: Optional[int] = None
) -> Union[torch.device, List[torch.device]]:
    """
    Initialize PyTorch program with specified settings.

    This function provides a comprehensive setup for PyTorch-based deep learning
    programs, including device selection, random seed initialization, and various
    performance and reproducibility settings.

    Args:
        device_name: Device(s) to use ('cuda', 'cpu', or device indices)
        seed: Random seed for reproducibility
        use_cudnn: Whether to enable cuDNN
        deterministic: Whether to enable deterministic mode
        benchmark: Whether to enable cuDNN benchmark mode
        use_tf32: Whether to allow TF32 precision
        max_threads: Maximum number of threads to use

    Returns:
        Single device or list of devices

    Note:
        When deterministic=True, certain operations may be slower but results
        will be reproducible across runs.
    """
    # Set thread limits if specified
    if max_threads is not None:
        torch.set_num_threads(max_threads)  # intraop
        if torch.get_num_interop_threads() != max_threads:
            torch.set_num_interop_threads(max_threads)  # interop
        try:
            import mkl
        except:
            pass
        else:
            mkl.set_num_threads(max_threads)

    # Set random seeds
    if seed is not None:
        random.seed(seed)
        seed += 1
        np.random.seed(seed)
        seed += 1
        torch.manual_seed(seed)

    # Handle device specification
    if isinstance(device_name, (str, int)):
        device_name = [device_name]

    # Initialize devices
    devices = []
    for t in reversed(device_name):
        t_device = torch.device(t)
        devices.append(t_device)
        if t_device.type == 'cuda':
            assert torch.cuda.is_available()
            torch.cuda.set_device(t_device)
            if seed is not None:
                seed += 1
                torch.cuda.manual_seed(seed)
    devices.reverse()

    # Configure PyTorch backend
    torch.backends.cudnn.enabled = use_cudnn
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark

    if hasattr(torch.backends.cudnn, 'allow_tf32'):
        torch.backends.cudnn.allow_tf32 = use_tf32
        torch.backends.cuda.matmul.allow_tf32 = use_tf32

    return devices if len(devices) > 1 else devices[0]
