import torch
from torch.utils.data import Dataset, DataLoader
import lightning as L
import json
from pathlib import Path
from typing import Optional, Tuple, List, Union
from data.time_series_dataset import (
    ClassifierDataset,
    MaskGeneratorDataset,
    TS2VecDataset,
    COLLATE_FN
)


class TimeSeriesDataModule(L.LightningDataModule):
    """时间序列数据模块"""
    train_dataset = None
    val_dataset = None
    test_dataset = None
    predict_dataset = None

    
    def __init__(
        self,
        data_path: Union[str, Path],
        mode: str = 'classifier',
        batch_size: int = 32,
        val_volume: int = 50,
        test_volume: Optional[int] = None,
        global_maximum: Optional[List[Union[float, int]]] = None,
        num_workers: int = 0,
        shuffle: bool = True,
        preload: bool = True,
        seed: Optional[int] = None,
        additional_kwargs: Optional[dict] = None,
    ):
        """
        Args:
            data_path: 数据集路径。可以是：
                1. 包含dataset_info.json的目录路径
                2. dataset_info.json文件的直接路径
            mode: 数据集模式，可选值：'classifier', 'mask_generator', 'ts2vec'
            batch_size: 批次大小
            num_workers: 数据加载线程数
            global_maximum: 全局归一化参数, 若不给出则使用数据集的归一化参数
            max_length: 最大序列长度（仅用于ts2vec模式）
            val_volume: 验证集容量
            test_volume: 测试集容量
            preload: 是否预加载数据至内存
            shuffle: 是否打乱数据
            seed: 随机种子
        """
        super().__init__()
        self.data_path = Path(data_path)
        self.mode = mode
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_volume = val_volume
        self.test_volume = test_volume
        self.global_maximum = global_maximum
        self.preload = preload
        self.shuffle = shuffle
        self.seed = seed
        self.additional_kwargs = additional_kwargs
        
        # 处理数据路径
        if self.data_path.is_dir():
            # 如果是目录，尝试找到dataset_info.json
            self.info_path = self.data_path / 'dataset_info.json'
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
        
        # 设置数据集类
        if mode == 'classifier':
            self.dataset_class = ClassifierDataset
        elif mode == 'mask_generator':
            self.dataset_class = MaskGeneratorDataset
        else:  # ts2vec
            self.dataset_class = TS2VecDataset
    
    def setup(self, stage):
        if self.additional_kwargs is not None:
            additional_kwarg = self.additional_kwargs.get(stage, {})
        else:
            additional_kwarg = {}
        """准备数据集"""
        if stage == 'fit':
            # 创建完整数据集
            full_dataset = self.dataset_class(
                dataset_info=self.dataset_info,
                data_root=self.data_root,
                global_maximum=self.global_maximum,
                preload=self.preload,
                validation_check=True,
                **additional_kwarg
            )

            splited_datasets = full_dataset.split(
                self.val_volume, self.test_volume, seed=self.seed
            )
            if len(splited_datasets) == 3:
                self.train_dataset, self.val_dataset, self.test_dataset = splited_datasets
            else: # test_volume = None or 0
                self.train_dataset, self.val_dataset = splited_datasets
        if stage == 'test':
            if self.test_volume is None or self.test_volume == 0:
                raise ValueError('test_volume is 0 or not specified, can not initialize test dataloader')
            if not self.test_dataset:
                self.setup('fit')
        if stage == 'predict':
            self.predict_dataset = self.dataset_class(
                dataset_info=self.dataset_info,
                data_root=self.data_root,
                global_maximum=self.global_maximum,
                preload=False,
                validation_check=False,
                **additional_kwarg
            )

    
    def train_dataloader(self) -> DataLoader:
        """返回训练数据加载器"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=COLLATE_FN[self.mode]
        )
    
    def val_dataloader(self) -> DataLoader:
        """返回验证数据加载器"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=COLLATE_FN[self.mode]
        )
    
    def test_dataloader(self) -> DataLoader:
        """返回测试数据加载器"""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=COLLATE_FN[self.mode]
        )

    def predict_dataloader(self) -> DataLoader:
        """返回测试数据加载器"""
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=COLLATE_FN[self.mode]
        )


if __name__ == '__main__':
    data_path = r"S:\Datasets\boring_record_annotated"
    data_orig_path = r"S:\Datasets\boring_record_orig"
    mode = 'mask_generator'
    batch_size = 4

    datamodule = TimeSeriesDataModule(data_path, mode, batch_size)
    datamodule.setup('fit')
    a = datamodule.train_dataloader()

    ii = 0
