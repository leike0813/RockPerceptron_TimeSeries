"""
Statistical Mask Generator for ablation study.
This module provides a statistical-based alternative to the Transformer mask generator,
maintaining the same interface for direct replacement in experiments.
"""

import torch
import lightning as L
from typing import Optional, Tuple


class StatisticalMaskGenerator(L.LightningModule):
    """
    Optimized version of Statistical Mask Generator that identifies outliers based on IQR method.
    This version avoids loops and uses vectorized operations for better performance.
    """
    INPUT_TYPE = 'data'


    def __init__(self, iqr_multiplier: float = 1.5):
        """
        Initialize the Optimized Statistical Mask Generator.

        Args:
            d_model: Model dimension (kept for interface compatibility)
            nhead: Number of heads (kept for interface compatibility)
            dim_feedforward: Feedforward dimension (kept for interface compatibility)
            dropout: Dropout rate (kept for interface compatibility)
            num_encoder_layers: Number of encoder layers (kept for interface compatibility)
            iqr_multiplier: Multiplier for IQR range to determine outliers (default: 1.5)
        """
        super().__init__()
        self.iqr_multiplier = iqr_multiplier
        self.forward_mask = self.forward

    def forward(
            self,
            x: torch.Tensor,
            padding_mask: Optional[torch.Tensor] = None,
            native_attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Generate mask based on statistical outlier detection (vectorized implementation).

        Args:
            x: Input tensor of shape [batch_size, seq_len, d_in]
            padding_mask: Mask for padded positions (True indicates padding)
                         Shape: [batch_size, seq_len]
            native_attention_mask: Additional mask (True indicates positions to mask)
                                  Shape: [batch_size, seq_len]

        Returns:
            attention_mask: Generated mask (True indicates positions to mask)
                           Shape: [batch_size, seq_len]
        """
        batch_size, seq_len, d_in = x.shape
        device = x.device

        # Step 1: Combine padding_mask and native_attention_mask
        input_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

        if padding_mask is not None:
            input_mask = input_mask | padding_mask

        if native_attention_mask is not None:
            input_mask = input_mask | native_attention_mask

        # Create mask for valid positions (False = valid, True = masked)
        valid_mask = ~input_mask

        # Create a masked version of x where masked values are replaced with NaN
        # This allows us to use torch.nanquantile for vectorized quantile calculation
        x_masked = x.clone()

        # Expand mask to match x dimensions
        expanded_mask = valid_mask.unsqueeze(-1).expand_as(x)

        # Replace masked values with NaN
        x_masked = torch.where(expanded_mask, x, torch.tensor(float('nan'), device=device))

        # Step 2: Calculate IQR range for each batch and dimension
        # Reshape for batch-wise and dimension-wise quantile calculation
        x_reshaped = x_masked.transpose(1, 2)  # [batch_size, d_in, seq_len]

        # Calculate quartiles along sequence dimension
        q1 = torch.nanquantile(x_reshaped, 0.25, dim=2)  # [batch_size, d_in]
        q3 = torch.nanquantile(x_reshaped, 0.75, dim=2)  # [batch_size, d_in]

        # Calculate IQR
        iqr = q3 - q1  # [batch_size, d_in]

        # Calculate bounds
        lower_bound = q1 - self.iqr_multiplier * iqr  # [batch_size, d_in]
        upper_bound = q3 + self.iqr_multiplier * iqr  # [batch_size, d_in]

        # Step 3: Find outliers
        # Reshape bounds for broadcasting
        lower_bound = lower_bound.unsqueeze(1)  # [batch_size, 1, d_in]
        upper_bound = upper_bound.unsqueeze(1)  # [batch_size, 1, d_in]

        # Find values outside the IQR range
        below_lower = x < lower_bound
        above_upper = x > upper_bound

        # Combine to get outliers
        outliers = below_lower | above_upper

        # Only consider outliers in valid positions
        outliers = outliers & expanded_mask

        # Step 4: Combine outliers across feature dimension and with input_mask
        # Logical OR across the feature dimension
        outlier_mask = outliers.any(dim=2)

        # Combine with input_mask
        final_mask = input_mask | outlier_mask

        return final_mask

