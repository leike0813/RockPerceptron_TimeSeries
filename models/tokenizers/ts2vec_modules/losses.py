"""
Loss functions for TS2Vec implementation.

This module implements the hierarchical contrastive learning loss used in TS2Vec,
which combines instance-level and temporal-level contrastive losses. The hierarchical
structure helps learn both global and local temporal patterns in time series data.

Key Components:
1. Hierarchical Contrastive Loss: Combines instance and temporal losses across scales
2. Instance Contrastive Loss: Contrasts different time series instances
3. Temporal Contrastive Loss: Contrasts different timesteps within same instance

Mathematical Background:
- For a batch of N time series, we generate two augmented views (z1, z2)
- Instance loss pushes representations of same instance closer, different instances apart
- Temporal loss pushes representations of corresponding timesteps closer, different times apart
- Both losses use InfoNCE/NT-Xent formulation with cosine similarity and temperature

This code file is derived from the work by:
Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022).
TS2Vec: Towards Universal Representation of Time Series.
Proceedings of the AAAI Conference on Artificial Intelligence, 36(8), 8980-8987.
https://doi.org/10.1609/aaai.v36i8.20881

All rights reserved by the original authors.
"""

import torch
import torch.nn.functional as F


def hierarchical_contrastive_loss(z1, z2, alpha=0.5, temporal_unit=0):
    """
    Compute hierarchical contrastive loss across multiple temporal scales.

    The loss combines instance-level and temporal-level contrastive losses at
    different temporal scales, created by progressive max pooling operations.

    Args:
        z1 (torch.Tensor): First set of representations, shape (batch_size, seq_len, dim)
        z2 (torch.Tensor): Second set of representations, shape (batch_size, seq_len, dim)
        alpha (float): Weight balance between instance (alpha) and temporal (1-alpha) losses
        temporal_unit (int): Number of scales to skip before applying temporal loss

    Returns:
        torch.Tensor: Scalar loss value averaged across all scales

    The loss is computed as follows:
    1. Start with original sequences
    2. At each scale:
       - Compute instance loss (if alpha > 0)
       - Compute temporal loss (if scale >= temporal_unit and 1-alpha > 0)
       - Apply max pooling to create next scale
    3. Continue until sequence length becomes 1
    4. Average losses across all scales
    """
    loss = torch.tensor(0., device=z1.device)
    d = 0  # Scale counter

    # Process multiple scales until sequence length becomes 1
    while z1.size(1) > 1:
        # Instance-level contrastive loss
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)

        # Temporal-level contrastive loss (after temporal_unit scales)
        if d >= temporal_unit:
            if 1 - alpha != 0:
                loss += (1 - alpha) * temporal_contrastive_loss(z1, z2)

        d += 1
        # Create next scale by max pooling with kernel size 2
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

    # Handle final scale when sequence length is 1
    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)
        d += 1

    return loss / d  # Average across all scales


def instance_contrastive_loss(z1, z2):
    """
    Compute instance-level contrastive loss using InfoNCE/NT-Xent formulation.

    This loss pushes representations of the same time series instance (from different
    views) closer together while pushing representations of different instances apart.

    Args:
        z1 (torch.Tensor): First set of representations, shape (batch_size, seq_len, dim)
        z2 (torch.Tensor): Second set of representations, shape (batch_size, seq_len, dim)

    Returns:
        torch.Tensor: Scalar loss value

    Implementation details:
    1. Concatenate z1 and z2 to create 2B sequences
    2. Compute similarity matrix between all pairs
    3. For each anchor, treat its counterpart in other view as positive
    4. All other sequences (in both views) serve as negatives
    5. Compute NCE loss using log_softmax
    """
    B, T = z1.size(0), z1.size(1)  # batch size and sequence length
    if B == 1:
        return z1.new_tensor(0.)  # Cannot compute loss with single instance

    # Concatenate and transpose to shape (T, 2B, C)
    z = torch.cat([z1, z2], dim=0)  # 2B x T x C
    z = z.transpose(0, 1)  # T x 2B x C

    # Compute similarity matrix
    sim = torch.matmul(z, z.transpose(1, 2))  # T x 2B x 2B

    # Extract logits, excluding self-similarity
    # Lower triangle (excluding diagonal) and upper triangle (excluding diagonal)
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # T x 2B x (2B-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]

    # Convert to negative log-likelihood
    logits = -F.log_softmax(logits, dim=-1)

    # Compute loss using positive pairs
    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss


def temporal_contrastive_loss(z1, z2):
    """
    Compute temporal-level contrastive loss using InfoNCE/NT-Xent formulation.

    This loss pushes representations of corresponding timesteps (from different
    views) closer together while pushing representations of different timesteps apart.

    Args:
        z1 (torch.Tensor): First set of representations, shape (batch_size, seq_len, dim)
        z2 (torch.Tensor): Second set of representations, shape (batch_size, seq_len, dim)

    Returns:
        torch.Tensor: Scalar loss value

    Implementation details:
    1. Concatenate z1 and z2 along time dimension to create sequences of length 2T
    2. Compute similarity matrix between all timesteps
    3. For each timestep, treat corresponding timestep in other view as positive
    4. All other timesteps (in both views) serve as negatives
    5. Compute NCE loss using log_softmax
    """
    B, T = z1.size(0), z1.size(1)  # batch size and sequence length
    if T == 1:
        return z1.new_tensor(0.)  # Cannot compute loss with single timestep

    # Concatenate along time dimension: B x 2T x C
    z = torch.cat([z1, z2], dim=1)  # B x 2T x C

    # Compute similarity matrix
    sim = torch.matmul(z, z.transpose(1, 2))  # B x 2T x 2T

    # Extract logits, excluding self-similarity
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # B x 2T x (2T-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]

    # Convert to negative log-likelihood
    logits = -F.log_softmax(logits, dim=-1)

    # Compute loss using positive pairs
    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss
