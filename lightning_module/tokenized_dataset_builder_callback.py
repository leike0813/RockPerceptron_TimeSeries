import os
import warnings
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Optional
import json

import torch
import numpy as np
from pytorch_framework.utils import CustomCfgNode as CN
from lightning_framework.callbacks import TSPredictionWriter


class TokenizedDatasetBuilderCallback(TSPredictionWriter):
    def __init__(self, output_dir, annotation_filename, data_subfld_name=None):
        super().__init__(output_dir, log_prediction=False, log_folder='', write_interval='batch')
        self.annotation_path = self.output_dir / annotation_filename
        self.data_subfld_name = data_subfld_name
        self.data_subfld = self.output_dir if data_subfld_name is None else self.output_dir / data_subfld_name
        self._metadata_fetched = False

    def on_predict_start(self, trainer, pl_module):
        try:
            self.metadata = trainer.datamodule.predict_dataset.metadata
            self._metadata_fetched = True
        except AttributeError:
            warnings.warn('Failed to fetch metadata from datamodule, using empty metadata instead')
            self.metadata = {
                'data_volume': 0
            }

        self.entries = []

        run_id = getattr(getattr(trainer, 'logger', None), 'run_id', None)
        if run_id is not None:
            _comments = 'Created from run: {run_id}'
            self.metadata['comments'] = self.metadata['comments'] + '\n' + _comments if self.metadata['comments'] is not None else _comments

    def write_on_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        prediction: Any,
        batch_indices: Optional[Sequence[int]],
        batch: Any,
        batch_idx: int,
        dataloader_idx: int,
    ) -> None:
        pred, entries = prediction
        assert len(pred) == 1
        suffix = list(pred.keys())[0]
        file_names = []
        for i, entry in enumerate(entries):
            entry = entry.copy()
            file_names.append(entry['name'])
            entry['data_path'] = f"{self.data_subfld_name}/{entry['name']}_{suffix}.npy"
            self.entries.append(entry)
            if not self._metadata_fetched:
                self.metadata['data_volume'] += 1

        self.write_prediction(pred, file_names, self.data_subfld, False, '', pl_module)

    def on_predict_end(self, trainer, pl_module):
        if not self._metadata_fetched:
            _max_length = 0
            for entry in self.entries:
                _max_length = max(_max_length, entry['length'])
            self.metadata['max_length'] = _max_length

        output_data = {'metadata': self.metadata, 'entries': self.entries}
        with open(self.annotation_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)