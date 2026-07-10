from pathlib import Path
import os
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from typing import Optional, Union, Callable, Any
from lightning.pytorch.loggers.mlflow import MLFlowLogger
from pytorch_framework.utils import CustomCfgNode as CN
from pytorch_framework.optimizers import build_optimizer
from pytorch_framework.lr_schedulers import build_scheduler
from .proxy import build_classifier_loss_function
from models.perceptron_modules import MLPPerceptron
from models.perceptron_modules.mlp import MLPPerceptron_PassThrough


class MLPPerceptron_Lightning_Module(L.LightningModule):
    def __init__(
            self,
            perceptron,
            loss_fn,
            optimizer,
            scheduler,
            config,
            hparams,
    ):
        super().__init__()
        self.perceptron = perceptron
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.hyper_parameters = hparams

    @classmethod
    def build(cls, config, passthrough=False):
        assert config.MODEL.PERCEPTRON.ARCH == 'MLP', 'MLPPerceptron_Lightning_Module can only build MLP architecture'
        config.defrost()
        config.MODEL.FILE_PATHS = [
            'models/__init__.py',
            'models/perceptron_modules/__init__.py',
            'models/perceptron_modules/mlp.py',
            'lightning_module/__init__.py',
            'lightning_module/mlp_perceptron_module.py',
        ]
        config.freeze()

        hparams = {}
        if passthrough:
            perceptron = MLPPerceptron_PassThrough(output_classes=config.MODEL.OUTPUT_CLASSES)
        else:
            perceptron = MLPPerceptron(
                input_dim=config.MODEL.PERCEPTRON.MLP.INPUT_DIM,
                hidden_dim=config.MODEL.DIM,
                output_classes=config.MODEL.OUTPUT_CLASSES,
                num_layers=config.MODEL.PERCEPTRON.NUM_LAYERS,
                dropout=config.MODEL.PERCEPTRON.DROPOUT_RATIO,
                activation=config.MODEL.PERCEPTRON.MLP.ACTIVATION,
            )
        hparams.update({
            'perceptron-arch': config.MODEL.PERCEPTRON.ARCH,
            'perceptron-layers': config.MODEL.PERCEPTRON.NUM_LAYERS,
            'perceptron-dropout-ratio': config.MODEL.PERCEPTRON.DROPOUT_RATIO,
            'perceptron-activation': config.MODEL.PERCEPTRON.MLP.ACTIVATION,
            'data-dim': config.MODEL.PERCEPTRON.MLP.INPUT_DIM,
            'feature-dim': config.MODEL.DIM,
        })
        config.MODEL.PERCEPTRON.MLP._visible(True)
        config.MODEL.PERCEPTRON.TRANSFORMER._visible(False)

        optimizer, optimizer_hparams = build_optimizer(perceptron, config.TRAIN.OPTIMIZER)
        scheduler, scheduler_hparams = build_scheduler(optimizer, config.TRAIN.LR_SCHEDULER)
        loss_fn, loss_fn_hparams = build_classifier_loss_function(config.TRAIN.LOSS_FUNC)
        hparams.update(optimizer_hparams)
        hparams.update(scheduler_hparams)
        hparams.update(loss_fn_hparams)

        return cls(
            perceptron=perceptron,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            hparams=hparams,
        )

    @property
    def output_columns(self):
        return (['name', ]
                + [f'Grade_{i}' for i in range(self.perceptron.output_classes[0])]
                + ['Grade_Label', ]
                + [f'UCS_{i}' for i in range(self.perceptron.output_classes[1])]
                + ['UCS_Label', ]
                + [f'KV_{i}' for i in range(self.perceptron.output_classes[2])]
                + ['KV_Label', ])

    def build_predict_output(self, name, grade_prob, ucs_prob, kv_prob, label):
        batch_size = grade_prob.size(0)
        output = []
        for i in range(batch_size):
            output.append([name[i], ] + grade_prob[i].tolist() + [label[i][0].item(), ] + ucs_prob[i].tolist() + [
                label[i][1].item(), ] + kv_prob[i].tolist() + [label[i][2].item(), ])

        return output

    def configure_inference(self):
        pass

    def forward(self, x):
        output = self.perceptron(x)
        grade_output, ucs_output, kv_output = torch.split(output, self.perceptron.output_classes, dim=-1)

        return grade_output.softmax(dim=-1), ucs_output.softmax(dim=-1), kv_output.softmax(dim=-1)

    def advance_batch(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, label, entries = batch
        output = self.perceptron(x)
        loss = self.loss_fn(output, label)

        grade_output, ucs_output, kv_output = torch.split(output, self.perceptron.output_classes, dim=-1)
        grade_label = label[:, 0]
        ucs_label = label[:, 1]
        kv_label = label[:, 2]
        return {'loss': loss,
                'metric_Grade': (grade_output, grade_label),
                'metric_UCS': (ucs_output, ucs_label),
                'metric_KV': (kv_output, kv_label)}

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
                self.result_fld = self.run_basefld / 'result'

    def teardown(self, stage):
        if stage == 'test':
            if self.run_basefld and (self.run_basefld / 'checkpoints').exists():
                shutil.rmtree(self.run_basefld / 'checkpoints')
            if hasattr(self, 'result_fld') and self.result_fld.exists():
                shutil.rmtree(self.result_fld)

    def on_fit_start(self):
        config_filename = '{arch}_RockPerceptron_{spec}_Recent.yaml'.format(
            arch=self.config.MODEL.PERCEPTRON.ARCH,
            spec=self.config.MODEL.SPEC_NAME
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
            config_filename_full = '{arch}_RockPerceptron_{spec}_Full.yaml'.format(
                arch=self.config.MODEL.PERCEPTRON.ARCH,
                spec=self.config.MODEL.SPEC_NAME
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
            for path in self.config.MODEL.FILE_PATHS:
                self.logger.experiment.log_artifact(self.logger._run_id, path, f'model')

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return self.advance_batch(batch, batch_idx)

    def validation_step(self, batch: Any, batch_idx: int):
        return self.advance_batch(batch, batch_idx)

    def test_step(self, batch, batch_idx):
        return self.advance_batch(batch, batch_idx)

    def predict_step(self, batch, batch_idx):
        if len(batch) == 3: # with label and entry
            x, label, entries = batch
        else:
            x = batch
            batch_size = x.size(0)
            label = torch.zeros((batch_size, 3), dtype=torch.long)
            entries = [{'name': ''} for _ in range(batch_size)]

        grade_prob, ucs_prob, kv_prob = self(x)
        return self.build_predict_output([entry['name'] for entry in entries], grade_prob, ucs_prob, kv_prob, label)

    def configure_optimizers(self):
        """
                Configure the optimizer for training.
                """
        return {
            'optimizer': self.optimizer,
            'lr_scheduler': self.scheduler,
        }