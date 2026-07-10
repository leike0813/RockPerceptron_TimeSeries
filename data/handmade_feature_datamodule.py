import os
from pathlib import Path
from typing import Optional, Union, Tuple, List, Sequence, cast
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import lightning as L
from .time_series_dataset import ClassifierDataset
from .data_provider import MemoryDataProvider, StorageDataProvider


class HandmadeFeatureDataset(ClassifierDataset):
    def __init__(
            self,
            dataset_info: dict,
            data_root: Path,
            global_maximum: Optional[dict] = None,
            preload: bool = True,
            validation_check: bool = True,
            tensor_output: bool = True
    ):
        self.metadata = dataset_info['metadata']
        self.entries = dataset_info['entries']
        self.data_root = Path(data_root)
        self.tensor_output = tensor_output

        if preload:
            self.provider = MemoryDataProvider(dataset_info, data_root)
        else:
            self.provider = StorageDataProvider(dataset_info, data_root)

        if validation_check:
            self.valid_entries = [
                entry for entry in self.entries
                if entry['class_label']
            ]
        else:
            self.valid_entries = self.entries

        self.max_values = []
        self.min_values = []
        if global_maximum is not None:
            self.max_values = global_maximum['max']
            self.min_values = global_maximum['min']
        else:
            self.max_values = self.metadata['global_statistics']['max']
            self.min_values = self.metadata['global_statistics']['min']
        self.max_values = np.array(self.max_values)
        self.min_values = np.array(self.min_values)

        self.build_index()

    def normalize_data(self, data: np.ndarray) -> np.ndarray:
        """归一化数据"""
        return (data - self.min_values) / (self.max_values - self.min_values)

    def convert_csv(self, *args, **kwargs):
        raise NotImplementedError

    def __getitem__(self, idx: int):
        entry = self.valid_entries[idx]
        data = self.load_data(entry)
        label = entry['class_label']

        if self.tensor_output:
            data = torch.FloatTensor(data)
            label = torch.LongTensor(label)
        else:
            label = np.array(label, dtype=np.int64)

        return data, label, entry


def handmade_feature_collate_fn(batch: List[Tuple]) -> Tuple:
    """处理变长序列的批次整理函数"""
    # 获取批次中的最大长度
    max_len = max(x[0].size(0) for x in batch)

    # 准备批次数据
    batch_size = len(batch)

    data = []
    labels = []
    entries = []

    # 填充数据和掩膜
    for i, (sample_data, sample_label, sample_entry) in enumerate(batch):
        data.append(sample_data)
        labels.append(sample_label)
        entries.append(sample_entry)

    data = torch.stack(data)
    labels = torch.stack(labels)

    return data, labels, entries


class HandmadeFeatureDataModule(L.LightningDataModule):
    train_dataset = None
    val_dataset = None
    test_dataset = None
    predict_dataset = None

    def __init__(
            self,
            data_path: Union[str, Path],
            batch_size: int = 32,
            val_volume: int = 50,
            test_volume: Optional[int] = None,
            global_maximum: Optional[dict] = None,
            num_workers: int = 0,
            shuffle: bool = True,
            preload: bool = True,
            seed: Optional[int] = None
    ):
        super().__init__()
        self.data_path = Path(data_path)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_volume = val_volume
        self.test_volume = test_volume
        self.global_maximum = global_maximum
        self.shuffle = shuffle
        self.preload = preload
        self.seed = seed

        # 处理数据路径
        if self.data_path.is_dir():
            # 如果是目录，尝试找到dataset_info_handmade.json
            self.info_path = self.data_path / 'dataset_info_handmade.json'
            self.data_root = self.data_path
        else:
            # 如果是文件，验证是否为json文件
            if self.data_path.suffix.lower() != '.json':
                raise ValueError(f"Invalid file type: {self.data_path}. Expected a JSON file.")
            self.info_path = self.data_path
            self.data_root = self.data_path.parent

        # 验证并加载数据集信息文件
        if not self.info_path.exists():
            raise FileNotFoundError(f"Dataset info file not found: {self.info_path}")

        try:
            with open(self.info_path, 'r', encoding='utf-8') as f:
                self.dataset_info = json.load(f)
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON file: {self.info_path}")

    @classmethod
    def build(cls, config):
        config.defrost()
        additional_kwargs = config.DATA.DATAMODULE.pop('ADDITIONAL_KWARGS')
        config.DATA.DATAMODULE.batch_size = config.TRAIN.BATCH_SIZE
        config.DATA.DATAMODULE.global_maximum = None
        config.DATA.DATAMODULE.pop('mode')
        if hasattr(config.DATA.DATAMODULE, 'max_length'):
            config.DATA.DATAMODULE.pop('max_length')
        config.freeze()

        return cls(
            data_path=os.path.join(config.ENVIRONMENT.DATA_BASE_PATH, config.DATA.DATA_PATH),
            **config.DATA.DATAMODULE
        )

    def setup(self, stage):
        if stage == 'fit':
            full_dataset = HandmadeFeatureDataset(
                dataset_info=self.dataset_info, data_root=self.data_root,
                global_maximum=self.global_maximum, preload=self.preload,
                tensor_output=True
            )

            splited_datasets = full_dataset.split(
                self.val_volume, self.test_volume, seed=self.seed
            )
            if len(splited_datasets) == 3:
                self.train_dataset, self.val_dataset, self.test_dataset = splited_datasets
            else:  # test_volume = None or 0
                self.train_dataset, self.val_dataset = splited_datasets
        if stage == 'test':
            if self.test_volume is None or self.test_volume == 0:
                raise ValueError('test_volume is 0 or not specified, can not initialize test dataloader')
            if not self.test_dataset:
                self.setup('fit')
        if stage == 'predict':
            self.predict_dataset = HandmadeFeatureDataset(
                dataset_info=self.dataset_info, data_root=self.data_root,
                global_maximum=self.global_maximum, preload=False,
                tensor_output=True
            )

    def train_dataloader(self) -> DataLoader:
        """返回训练数据加载器"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=handmade_feature_collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        """返回验证数据加载器"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=handmade_feature_collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        """返回测试数据加载器"""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=handmade_feature_collate_fn,
        )

    def predict_dataloader(self) -> DataLoader:
        """返回测试数据加载器"""
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=handmade_feature_collate_fn,
        )


if __name__ == '__main__':
    import json
    data_root = Path(r"S:\Datasets\boring_record_annotated")
    dataset_info = json.load(open(data_root / "dataset_info_handmade.json", 'r', encoding='utf-8'))

    dataset = HandmadeFeatureDataset(dataset_info, data_root, tensor_output=False)
    for data in dataset:
        print(data)