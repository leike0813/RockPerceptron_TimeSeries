from pathlib import Path
import os
import shutil
import torch
import lightning as L
import torch.nn.functional as F
from typing import Optional, Union, Any, Dict, Tuple
from lightning.pytorch.loggers.mlflow import MLFlowLogger



class MaskGenerator_Lightning_Module(L.LightningModule):
    """
    PyTorch Lightning module for training and using Mask Generators.
    """

    def __init__(
        self,
        model,
        tokenizer,
        loss_fn,
        optimizer,
        scheduler,
        config,
        visualizer: Optional[Any] = None,
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.tokenizer.freeze()
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.visualizer = visualizer
        self.config = config

    def forward(self, x, padding_mask=None, native_attention_mask=None):
        x = self.tokenizer(x)
        return self.model.forward_mask(x, padding_mask, native_attention_mask)

    def advance_batch(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, padding_mask, native_attention_mask, start_indices, end_indices, abnormal_masks, entries = batch
        x = self.tokenizer(x)
        output_logits = self.model(x, padding_mask, native_attention_mask)
        loss = self.loss_fn(output_logits, (start_indices, end_indices, abnormal_masks), padding_mask)

        return {'loss': loss,
                'metric_Start': (output_logits[..., 0], start_indices),
                'metric_End': (output_logits[..., 1], end_indices),
                'metric_Mask': (output_logits[..., 2], abnormal_masks)}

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
        config_filename = '{type}_MaskGen_{spec}_Recent.yaml'.format(
            type=self.config.MODEL.MASK_GENERATOR.TYPE,
            spec=self.config.MODEL.MASK_GENERATOR.SPEC_NAME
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
            config_filename_full = '{type}_MaskGen_{spec}_Full.yaml'.format(
                type=self.config.MODEL.MASK_GENERATOR.TYPE,
                spec=self.config.MODEL.MASK_GENERATOR.SPEC_NAME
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
            for path in self.config.MODEL.MASK_GENERATOR.FILE_PATHS:
                self.logger.experiment.log_artifact(self.logger._run_id, path, f'model')

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return self.advance_batch(batch, batch_idx)

    def validation_step(self, batch: Any, batch_idx: int):
        return self.advance_batch(batch, batch_idx)

    def test_step(self, batch, batch_idx):
        return self.advance_batch(batch, batch_idx)

    def predict_step(self, batch, batch_idx):
        x, padding_mask, native_attention_mask, start_indices, end_indices, abnormal_masks, entries = batch
        feature = self.tokenizer(x)
        output_logits = self.model(feature)
        if self.visualizer:
            img_paths = self.visualizer(x.detach().cpu(), output_logits.detach().cpu(), padding_mask.detach().cpu())
            if self.mlflow_logger_available:
                for img_path in img_paths:
                    self.logger.experiment.log_artifact(self.logger._run_id, img_path, f'inference_example')

    def configure_optimizers(self):
        """
                Configure the optimizer for training.
                """
        return {
            'optimizer': self.optimizer,
            'lr_scheduler': self.scheduler,
        }

