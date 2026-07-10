"""
PyTorch Lightning module for TS2Vec model.

This module implements the training and inference logic for the TS2Vec model
using PyTorch Lightning framework. It handles the training process, including
data augmentation, loss computation, and optimization.

Reference:
Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022).
TS2Vec: Towards Universal Representation of Time Series.
AAAI Conference on Artificial Intelligence, 36(8), 8980-8987.
"""

from pathlib import Path
import os
import shutil
import torch
import lightning as L
import torch.nn.functional as F
from typing import Optional, Union, Any, Dict, Tuple
from lightning.pytorch.loggers.mlflow import MLFlowLogger

from models.tokenizers.ts2vec_modules.losses import hierarchical_contrastive_loss
from models.tokenizers.ts2vec_modules.utils import (
    take_per_row,
    torch_pad_nan,
    split_with_nan,
    centerize_vary_length_series
)


class TS2Vec_Lightning_Module(L.LightningModule):
    """
    PyTorch Lightning module for training and using TS2Vec models.

    This module handles:
    - Model initialization and training
    - Data augmentation during training
    - Loss computation and optimization
    - Inference with various encoding options
    """

    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        config,
        max_train_length: Optional[int] = None,
        temporal_unit: int = 0,
        visualizer: Optional[Any] = None,
    ):
        """
        Initialize the TS2Vec Lightning module.

        Args:
            input_dims: Input dimension (1 for univariate time series)
            output_dims: Output representation dimension
            hidden_dims: Hidden dimension of the encoder
            depth: Number of residual blocks in encoder
            device: Device to use ('cuda' or 'cpu')
            lr: Learning rate
            max_train_length: Maximum sequence length for training
            temporal_unit: Minimum unit for temporal contrast
        """
        super().__init__()
        # Core model
        self.model = model

        # Training parameters
        self.max_train_length = max_train_length
        self.temporal_unit = temporal_unit

        self.optimizer = optimizer
        self.scheduler = scheduler
        self.visualizer = visualizer
        self.config = config

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[str] = None,
        encoding_window: Optional[Union[str, int]] = None
    ) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, features)
            mask: Optional masking strategy
            encoding_window: Optional pooling strategy

        Returns:
            Encoded representations
        """
        return self.model(x, mask, encoding_window)

    def forward_contrastive(self, x: torch.Tensor):
        # Random crop if sequence is too long
        if self.max_train_length is not None and x.size(1) > self.max_train_length:
            window_offset = torch.randint(x.size(1) - self.max_train_length + 1, (1,)).item()
            x = x[:, window_offset:window_offset + self.max_train_length]

        # Random cropping for data augmentation
        ts_l = x.size(1)

        # Determine crop lengths and positions
        crop_l = torch.randint(
            2 ** (self.temporal_unit + 1),
            ts_l + 1,
            (1,)
        ).item()
        crop_left = torch.randint(ts_l - crop_l + 1, (1,)).item()
        crop_right = crop_left + crop_l
        crop_eleft = torch.randint(crop_left + 1, (1,)).item()
        crop_eright = torch.randint(crop_right, ts_l + 1, (1,)).item()
        crop_offset = torch.randint(
            -crop_eleft,
            ts_l - crop_eright + 1,
            (x.size(0),)
        )

        # Generate two augmented views
        out1 = self.model._net(take_per_row(x, crop_offset + crop_eleft, crop_right - crop_eleft))
        out1 = out1[:, -crop_l:]

        out2 = self.model._net(take_per_row(x, crop_offset + crop_left, crop_eright - crop_left))
        out2 = out2[:, :crop_l]

        return out1, out2

    def get_run_basefld(self):
        if self.trainer.checkpoint_callback:
            _run_basefld = Path(self.trainer.checkpoint_callback.dirpath).parent
            if self.mlflow_logger_available:
                if _run_basefld.name == self.logger.run_id:
                    print(f"Successfully got run base folder: {_run_basefld}")
                else:
                    print(f"Checkpoint callback folder mismatch with run id\nFailed to get run base folder")
                    _run_basefld = None
            else:
                if _run_basefld == Path(self.logger.log_dir):
                    print(f"MLFlow logger not available\nSuccessfully got run base folder: {_run_basefld}")
                else:
                    print(f"MLFlow logger not available\nCheckpoint callback folder mismatch with logger folder\nFailed to get run base folder")
                    _run_basefld = None
        else:
            if self.mlflow_logger_available:
                _run_basefld = (Path(self.trainer.default_root_dir) / self.logger.experiment_id) / self.logger.run_id
                print(f"Unable to detect checkpoint callback\nThe run base folder should be: {_run_basefld}")
            else:
                _run_basefld = Path(self.trainer.logger.log_dir)
                print(f"Unable to detect checkpoint callback\nMLFlow logger not available\nThe run base folder should be: {_run_basefld}")

        return _run_basefld

    def advance_batch(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """
        Training step logic.

        Implements the core training logic including:
        1. Data augmentation through random cropping
        2. Forward passes through the encoder
        3. Loss computation

        Args:
            batch: Input batch from dataloader
            batch_idx: Index of current batch

        Returns:
            Computed loss value
        """
        x = batch[0]

        out1, out2 = self.forward_contrastive(x)

        # Compute loss
        loss = hierarchical_contrastive_loss(
            out1,
            out2,
            temporal_unit=self.temporal_unit
        )
        return loss

    def setup(self, stage):
        self.mlflow_logger_available = isinstance(self.logger, MLFlowLogger)
        self.run_basefld = self.get_run_basefld()
        if stage in ['fit', 'test']:
            if self.run_basefld:
                self.inference_example_fld = self.run_basefld / 'inference_example'
        if stage == 'predict':
            if self.visualizer:
                self.inference_example_fld = self.run_basefld / 'inference_example'
                self.visualizer.basefld = self.inference_example_fld
                if self.mlflow_logger_available:
                    self.visualizer.initialize_run(self.logger._run_id)

    def teardown(self, stage):
        if stage == 'test':
            if self.run_basefld and (self.run_basefld / 'checkpoints').exists():
                shutil.rmtree(self.run_basefld / 'checkpoints')
        if stage == 'predict':
            if hasattr(self, 'inference_example_fld') and self.inference_example_fld.exists():
                shutil.rmtree(self.inference_example_fld)

    def on_fit_start(self):
        config_filename = '{type}_{spec}_Recent.yaml'.format(
            type=self.config.MODEL.TOKENIZER.TYPE,
            spec=self.config.MODEL.TOKENIZER.SPEC_NAME
        )
        config_out_file = os.path.join(
            os.path.join(self.config.ENVIRONMENT.PROJECT_PATH, self.config.CONFIG_OUTPUT_PATH),
            config_filename
        )
        with open(config_out_file, "w") as f:
            f.write(self.config.dump_visible())
        if self.mlflow_logger_available:
            self.logger.experiment.log_artifact(self.logger._run_id, config_out_file, f'config')

        if self.config.FULL_DUMP:
            config_filename_full = '{type}_{spec}_Full.yaml'.format(
                type=self.config.MODEL.TOKENIZER.TYPE,
                spec=self.config.MODEL.TOKENIZER.SPEC_NAME
            )
            config_full_out_file = os.path.join(
                os.path.join(self.config.ENVIRONMENT.PROJECT_PATH, self.config.CONFIG_OUTPUT_PATH),
                config_filename_full
            )
            with open(config_full_out_file, "w") as f:
                f.write(self.config.dump())
            if self.mlflow_logger_available:
                self.logger.experiment.log_artifact(self.logger._run_id, config_full_out_file, f'config')

        if self.mlflow_logger_available:
            for path in self.config.MODEL.TOKENIZER.FILE_PATHS:
                self.logger.experiment.log_artifact(self.logger._run_id, path, f'model')

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return self.advance_batch(batch, batch_idx)

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        """
        Called at the end of each training batch.

        Updates the SWA model parameters.
        """
        self.model.update_swa()

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        return self.advance_batch(batch, batch_idx)

    def test_step(self, batch, batch_idx):
        return self.advance_batch(batch, batch_idx)

    def predict_step(self, batch, batch_idx):
        x, entries = batch
        features = self.model(x)
        if self.visualizer:
            img_paths = self.visualizer(features.detach().cpu(), x.detach().cpu())
            if self.mlflow_logger_available:
                for img_path in img_paths:
                    self.logger.experiment.log_artifact(self.logger._run_id, img_path, f'inference_example')

        return {'feature': features.permute(0, 2, 1)}, entries # length as the 2nd dimension, to match with the original data

    def configure_optimizers(self):
        """
        Configure the optimizer for training.
        """
        return {
            'optimizer': self.optimizer,
            'lr_scheduler': self.scheduler,
        }

    def encode_sliding(
        self,
        x: torch.Tensor,
        encoding_window: Optional[Union[str, int]] = None,
        sliding_length: int = None,
        sliding_padding: int = 0,
        causal: bool = False,
        mask: Optional[str] = None
    ) -> torch.Tensor:
        """
        Encode time series using sliding window inference.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, features)
            encoding_window: Pooling strategy
            sliding_length: Length of sliding window
            sliding_padding: Padding for sliding windows
            causal: Whether to use only past information
            mask: Masking strategy

        Returns:
            Encoded representations
        """
        org_training = self.training
        self.eval()

        n_samples, ts_l, _ = x.size()

        with torch.no_grad():
            reprs = []
            for i in range(0, ts_l, sliding_length):
                # Calculate window boundaries
                l = i - sliding_padding
                r = i + sliding_length + (sliding_padding if not causal else 0)

                # Pad the window if needed
                x_sliding = torch_pad_nan(
                    x[:, max(l, 0):min(r, ts_l)],
                    left=-l if l < 0 else 0,
                    right=r - ts_l if r > ts_l else 0,
                    dim=1
                )

                # Get representations for the window
                out = self.forward(
                    x_sliding,
                    mask=mask,
                    encoding_window=encoding_window
                )

                if encoding_window == 'full_series':
                    reprs.append(out)
                else:
                    # Take only the relevant part (remove padding)
                    pad_l = sliding_padding if l > 0 else sliding_padding + l
                    pad_r = sliding_padding if r < ts_l else sliding_padding + r - ts_l
                    out = out[:, pad_l:out.size(1) - pad_r]
                    reprs.append(out)

            # Combine all window representations
            out = torch.cat(reprs, dim=1)

            if encoding_window == 'full_series':
                out = F.max_pool1d(
                    out.transpose(1, 2),
                    kernel_size=out.size(1)
                ).squeeze(1)

        self.train(org_training)
        return out
