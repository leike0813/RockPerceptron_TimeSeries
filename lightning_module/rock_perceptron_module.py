from pathlib import Path
import os
import shutil
import torch
import torch.nn as nn
import lightning as L
from pytorch_framework.utils import CustomCfgNode as CN
from models.mask_generators import build_mask_generator, DummyMaskGenerator
from typing import Optional, Union, Callable, Any
from lightning.pytorch.loggers.mlflow import MLFlowLogger


class RockPerceptron_Lightning_Module(L.LightningModule):
    def __init__(
            self,
            tokenizer: nn.Module,
            perceptron: nn.Module,
            mask_generator: Union[nn.Module, CN],
            loss_fn,
            optimizer,
            scheduler,
            config,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.tokenizer.freeze()
        self.perceptron = perceptron
        self.mask_generator = mask_generator
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config

        if isinstance(mask_generator, CN):
            self._mask_generator_initialized = False
            self.__MODE = "train"
        elif isinstance(mask_generator, nn.Module):
            self._mask_generator_initialized = True
            self.__MODE = "inference"
            self.mask_generator.freeze()
        else:
            raise ValueError("mask_generator must be either nn.Module or ConfigNode")

    @property
    def output_columns(self):
        return (['name', ]
                + [f'Grade_{i}' for i in range(self.perceptron.output_classes[0])]
                + ['Grade_Label',]
                + [f'UCS_{i}' for i in range(self.perceptron.output_classes[1])]
                + ['UCS_Label',]
                + [f'KV_{i}' for i in range(self.perceptron.output_classes[2])]
                + ['KV_Label',])

    def build_predict_output(self, name, grade_prob, ucs_prob, kv_prob, label):
        batch_size = grade_prob.size(0)
        output = []
        for i in range(batch_size):
            output.append([name[i], ] + grade_prob[i].tolist() + [label[i][0].item(), ] + ucs_prob[i].tolist() + [label[i][1].item(), ] + kv_prob[i].tolist() + [label[i][2].item(), ])

        return output

    def lazy_load_mask_generator(self):
        if self._mask_generator_initialized:
            print("Mask generator already initialized")
        else:
            self.mask_generator, _ = build_mask_generator(self.mask_generator)
            self._mask_generator_initialized = True
            self.mask_generator.freeze()

    def configure_inference(self):
        self.lazy_load_mask_generator()
        self.__MODE = "inference"

    def forward(self, x, padding_mask=None, native_attn_mask=None):
        """
            前向传播（推理模式）

            Args:
                x: 输入数据 [batch_size, seq_len, data_dim]
                padding_mask: 填充掩码 [batch_size, seq_len]
                native_attn_mask: 初始注意力掩码（向量形式） [batch_size, seq_len]

            Returns:
                模型输出
            """
        if not self._mask_generator_initialized:
            raise RuntimeError("MaskGenerator is not initialized.")

        # 1. 通过tokenizer提取特征
        features = self.tokenizer(x) # [batch_size, seq_len, dim]

        ## 由于mask_generator的位置编码与主模型独立，因此在送入mask_generator之前不需要先添加位置编码
        # 2. 通过MaskGenerator生成掩码
        if self.mask_generator.INPUT_TYPE == 'data':
            attention_mask = self.mask_generator.forward_mask(x, padding_mask, native_attn_mask)
        else: # INPUT_TYPE == 'feature', or something else
            attention_mask = self.mask_generator.forward_mask(features, padding_mask, native_attn_mask)

        # 3. 通过RockPerceptron主模块
        output = self.perceptron(features, padding_mask, attention_mask) # [batch_size, 18]

        # 4. Split output into three parts (5, 8, 5)
        grade_output, ucs_output, kv_output = torch.split(output, self.perceptron.output_classes, dim=-1) # [batch_size, 5], [batch_size, 8], [batch_size, 5]
        return grade_output.softmax(dim=-1), ucs_output.softmax(dim=-1), kv_output.softmax(dim=-1)

    def advance_batch(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, padding_mask, attention_mask, label, entries = batch
        features = self.tokenizer(x)
        output = self.perceptron(features, padding_mask, attention_mask)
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
        if len(batch) == 5: # with label and entry
            x, padding_mask, attention_mask, label, entries = batch
        else: # without label and entry
            x = batch[0]
            padding_mask = batch[1]
            attention_mask = batch[2]
            batch_size = x.size(0)
            label = torch.zeros((batch_size, 3), dtype=torch.long)
            entries = [{'name': ''} for _ in range(batch_size)]

        grade_prob, ucs_prob, kv_prob = self(x, padding_mask, attention_mask)
        return self.build_predict_output([entry['name'] for entry in entries], grade_prob, ucs_prob, kv_prob, label)

    def configure_optimizers(self):
        """
                Configure the optimizer for training.
                """
        return {
            'optimizer': self.optimizer,
            'lr_scheduler': self.scheduler,
        }








