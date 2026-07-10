"""
Pre-processing utilities for time series data.
Provides various smoothing methods including:
- Simple Moving Average (SMA)
- Weighted Moving Average (WMA)
- Exponential Moving Average (EMA)
- Moving Median (MM)
- Savitzky-Golay Filter (SG)
"""

import torch
import torch.nn.functional as F
from typing import Optional, Union, Dict, Any
from dataclasses import dataclass
import numpy as np
from enum import Enum, auto


class SmoothingMethod(Enum):
    """Enumeration of available smoothing methods."""
    SMA = auto()  # Simple Moving Average
    WMA = auto()  # Weighted Moving Average
    EMA = auto()  # Exponential Moving Average
    MM = auto()   # Moving Median
    SG = auto()   # Savitzky-Golay Filter


@dataclass
class SmoothingConfig:
    """Configuration for smoothing methods."""
    method: SmoothingMethod
    window_size: int = 5
    alpha: float = 0.3  # For EMA
    sg_order: int = 2   # For Savitzky-Golay
    center: bool = True
    min_periods: Optional[int] = None


class PreProcessor:
    """
    Time series data pre-processor supporting various smoothing methods.

    Methods:
        smooth: Apply smoothing to input tensor
        configure: Update smoothing configuration
    """

    def __init__(self, config: Optional[Union[SmoothingConfig, Dict[str, Any]]] = None):
        """
        Initialize PreProcessor with given configuration.

        Args:
            config: Smoothing configuration, either as SmoothingConfig object or dictionary
        """
        if config is None:
            config = SmoothingConfig(method=SmoothingMethod.SMA)
        elif isinstance(config, dict):
            config = self._dict_to_config(config)

        self.config = config
        self._validate_config()

    def _dict_to_config(self, config_dict: Dict[str, Any]) -> SmoothingConfig:
        """Convert dictionary to SmoothingConfig object."""
        method = config_dict.get('method', 'SMA')
        if isinstance(method, str):
            method = SmoothingMethod[method.upper()]

        return SmoothingConfig(
            method=method,
            window_size=config_dict.get('window_size', 5),
            alpha=config_dict.get('alpha', 0.3),
            sg_order=config_dict.get('sg_order', 2),
            center=config_dict.get('center', True),
            min_periods=config_dict.get('min_periods', None)
        )

    def _validate_config(self):
        """Validate configuration parameters."""
        if self.config.window_size < 1:
            raise ValueError("window_size must be positive")

        if self.config.method == SmoothingMethod.EMA:
            if not 0 < self.config.alpha <= 1:
                raise ValueError("alpha must be in (0, 1]")

        if self.config.method == SmoothingMethod.SG:
            if self.config.sg_order >= self.config.window_size:
                raise ValueError("sg_order must be less than window_size")

        if self.config.min_periods is not None:
            if self.config.min_periods < 1:
                raise ValueError("min_periods must be positive")
            if self.config.min_periods > self.config.window_size:
                raise ValueError("min_periods cannot be greater than window_size")

    def configure(self, config: Union[SmoothingConfig, Dict[str, Any]]):
        """
        Update smoothing configuration.

        Args:
            config: New configuration as SmoothingConfig object or dictionary
        """
        if isinstance(config, dict):
            config = self._dict_to_config(config)
        self.config = config
        self._validate_config()

    def _pad_tensor(self, x: torch.Tensor, pad_size: int) -> torch.Tensor:
        """
        Pad tensor for smoothing operations.

        Args:
            x: Input tensor of shape [batch_size, sequence_length, features]
            pad_size: Number of elements to pad on each side

        Returns:
            Padded tensor
        """
        if self.config.center:
            pad_left = pad_size // 2
            pad_right = pad_size - pad_left
        else:
            pad_left = pad_size
            pad_right = 0

        return F.pad(x.transpose(1, 2), (pad_left, pad_right), mode='replicate').transpose(1, 2)

    def _simple_moving_average(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Simple Moving Average smoothing."""
        batch_size, seq_len, features = x.shape
        window = self.config.window_size
        min_periods = self.config.min_periods or window

        # Pad the sequence
        pad_size = window - 1
        x_padded = self._pad_tensor(x, pad_size)

        # Initialize output tensor
        output = torch.zeros_like(x)

        # Compute moving average
        for i in range(seq_len):
            start_idx = i
            end_idx = i + window

            # Count valid periods
            valid_periods = window

            if valid_periods >= min_periods:
                output[:, i, :] = x_padded[:, start_idx:end_idx, :].mean(dim=1)
            else:
                output[:, i, :] = x[:, i, :]

        return output

    def _weighted_moving_average(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Weighted Moving Average smoothing."""
        batch_size, seq_len, features = x.shape
        window = self.config.window_size
        min_periods = self.config.min_periods or window

        # Create weights
        weights = torch.linspace(1, window, window, device=x.device)
        weights = weights / weights.sum()

        # Pad the sequence
        pad_size = window - 1
        x_padded = self._pad_tensor(x, pad_size)

        # Initialize output tensor
        output = torch.zeros_like(x)

        # Compute weighted moving average
        for i in range(seq_len):
            start_idx = i
            end_idx = i + window

            # Count valid periods
            valid_periods = window

            if valid_periods >= min_periods:
                window_data = x_padded[:, start_idx:end_idx, :]
                output[:, i, :] = (window_data * weights.view(1, -1, 1)).sum(dim=1)
            else:
                output[:, i, :] = x[:, i, :]

        return output

    def _exponential_moving_average(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Exponential Moving Average smoothing."""
        alpha = self.config.alpha
        output = x.clone()

        for i in range(1, x.shape[1]):
            output[:, i, :] = alpha * x[:, i, :] + (1 - alpha) * output[:, i-1, :]

        return output

    def _moving_median(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Moving Median smoothing."""
        batch_size, seq_len, features = x.shape
        window = self.config.window_size
        min_periods = self.config.min_periods or window

        # Pad the sequence
        pad_size = window - 1
        x_padded = self._pad_tensor(x, pad_size)

        # Initialize output tensor
        output = torch.zeros_like(x)

        # Compute moving median
        for i in range(seq_len):
            start_idx = i
            end_idx = i + window

            # Count valid periods
            valid_periods = window

            if valid_periods >= min_periods:
                output[:, i, :] = x_padded[:, start_idx:end_idx, :].median(dim=1)[0]
            else:
                output[:, i, :] = x[:, i, :]

        return output

    def _savitzky_golay(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Savitzky-Golay smoothing."""
        window = self.config.window_size
        order = self.config.sg_order

        # Convert to numpy for processing
        x_np = x.cpu().numpy()
        output = np.zeros_like(x_np)

        # Process each batch and feature independently
        for b in range(x.shape[0]):
            for f in range(x.shape[2]):
                # Get the signal
                signal = x_np[b, :, f]

                # Compute Savitzky-Golay coefficients
                half_window = (window - 1) // 2
                order_range = range(order + 1)
                pos = np.arange(-half_window, half_window + 1)
                A = np.vstack([pos**i for i in order_range]).T
                ATA = A.T @ A
                ATAinv = np.linalg.pinv(ATA)
                coeffs = ATAinv @ A.T

                # Apply filter
                padded = np.pad(signal, (half_window, half_window), mode='edge')
                output[b, :, f] = np.convolve(padded, coeffs[0], mode='valid')

        return torch.from_numpy(output).to(x.device)

    def smooth(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply configured smoothing method to input tensor.

        Args:
            x: Input tensor of shape [batch_size, sequence_length, features]

        Returns:
            Smoothed tensor of the same shape
        """
        if x.dim() != 3:
            raise ValueError("Input tensor must have shape [batch_size, sequence_length, features]")

        smoothing_methods = {
            SmoothingMethod.SMA: self._simple_moving_average,
            SmoothingMethod.WMA: self._weighted_moving_average,
            SmoothingMethod.EMA: self._exponential_moving_average,
            SmoothingMethod.MM: self._moving_median,
            SmoothingMethod.SG: self._savitzky_golay
        }

        return smoothing_methods[self.config.method](x)


# Example usage:
if __name__ == "__main__":
    # Create sample data
    batch_size, seq_len, features = 2, 100, 3
    x = torch.randn(batch_size, seq_len, features)

    # Initialize preprocessor with default settings (SMA)
    processor = PreProcessor()

    # Apply smoothing
    smoothed = processor.smooth(x)

    # Change configuration to use EMA
    processor.configure({
        'method': 'EMA',
        'alpha': 0.1
    })

    # Apply EMA smoothing
    smoothed_ema = processor.smooth(x)

    # Use Savitzky-Golay filter
    processor.configure(SmoothingConfig(
        method=SmoothingMethod.SG,
        window_size=11,
        sg_order=3
    ))

    # Apply Savitzky-Golay smoothing
    smoothed_sg = processor.smooth(x)
