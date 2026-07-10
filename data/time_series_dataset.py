import pandas as pd
import itertools
import torch
from torch.utils.data import Dataset, Subset
from torch import default_generator, randperm
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Sequence, cast
from .data_provider import MemoryDataProvider, StorageDataProvider


class TimeSeriesDataset(Dataset):
    """时间序列数据集基类"""

    def __init__(
            self,
            dataset_info: dict,
            data_root: Path,
            mode: str = 'classifier',
            global_maximum: Optional[List[float]] = None,
            preload: bool = True,
            validation_check: bool = True
    ):
        """
        Args:
            dataset_info: 数据集信息字典
            data_root: 数据集根目录
            mode: 数据集模式，可选值：'classifier', 'mask_generator', 'ts2vec'
        """
        self.metadata = dataset_info['metadata']
        self.entries = dataset_info['entries']
        self.data_root = Path(data_root)
        self.mode = mode

        if preload:
            self.provider = MemoryDataProvider(dataset_info, data_root)
        else:
            self.provider = StorageDataProvider(dataset_info, data_root)

        if validation_check:
            # 根据模式筛选有效数据
            if mode == 'classifier':
                self.valid_entries = [
                    entry for entry in self.entries
                    if entry['has_range_info'] and entry['class_label']
                ]
            elif mode == 'mask_generator':
                self.valid_entries = [
                    entry for entry in self.entries
                    if entry['has_range_info']
                ]
            else:  # ts2vec模式
                self.valid_entries = self.entries
        else:
            self.valid_entries = self.entries

        # 获取归一化参数
        self.max_values = []
        if global_maximum is not None:
            self.max_values = global_maximum
        else:
            for feature in self.metadata['data_order']:
                self.max_values.append(
                    self.metadata['global_statistics'][f'max_{feature}']
                )
        # if isinstance(self.max_values, (list, tuple)):
        self.max_values = np.array(self.max_values).reshape(-1, 1)

    def __len__(self) -> int:
        return len(self.valid_entries)

    def normalize_data(self, data: np.ndarray) -> np.ndarray:
        """归一化数据"""
        return data / self.max_values

    def load_data(self, entry: dict) -> np.ndarray:
        """加载并归一化数据

        处理相对路径和绝对路径
        """
        # data_path = Path(entry['data_path'])
        # if not data_path.is_absolute():
        #     data_path = self.data_root / data_path

        # data = np.load(data_path)
        data = self.provider[entry['data_path']]
        return self.normalize_data(data)

    def split(self, val_volume, test_volume=None, seed=None):
        if isinstance(seed, int):
            generator = torch.Generator().manual_seed(seed)
        else:
            generator = torch.Generator()

        assert val_volume > 0, "val_volume must be greater than 0"
        assert val_volume < len(self.valid_entries), "val_volume must be less than the number of valid entries"
        if test_volume is None or test_volume == 0:
            lengths = [len(self.valid_entries) - val_volume, val_volume]
        else:
            assert test_volume > 0, "test_volume must be greater than 0"
            assert (val_volume + test_volume) < len(self.valid_entries), "val_volume + test_volume must be less than the number of valid entries"
            lengths = [len(self.valid_entries) - val_volume - test_volume, val_volume, test_volume]

        indices = randperm(sum(lengths), generator=generator).tolist()
        lengths = cast(Sequence[int], lengths)
        return [
            Subset(self, indices[offset - length: offset])
            for offset, length in zip(itertools.accumulate(lengths), lengths)
        ]

    def convert_csv(self, output_path, fmt="%.2f", tsv=False):
        output_path = Path(output_path)
        for entry in self.entries:
            data_path = Path(entry['data_path'])
            if not data_path.is_absolute():
                data_path = self.data_root / data_path

            data = np.load(data_path)
            time_column = np.arange(data.shape[1])
            data = np.vstack([time_column, data])
            np.savetxt(
                output_path / f"{entry['name']}.{'csv' if not tsv else 'tsv'}",
                data.T,
                delimiter=',' if not tsv else '\t',
                fmt=fmt,
                header="\t".join(['time', ] + self.metadata['data_order']),
                comments=""
            )


class ClassifierDataset(TimeSeriesDataset):
    """分类器模式数据集"""

    def __init__(
            self,
            dataset_info: dict,
            data_root: Path,
            global_maximum: Optional[List[float]] = None,
            preload: bool = True,
            validation_check: bool = True,
            output_mask: bool = True
    ):
        super().__init__(dataset_info, data_root, mode='classifier', global_maximum=global_maximum, preload=preload, validation_check=validation_check)
        self.output_mask = output_mask
        self.build_index()

    def build_index(self):
        """构建索引"""
        self.index = pd.DataFrame(columns=['class', 'UCS', 'KV'])
        for entry in self.valid_entries:
            self.index.loc[len(self.index)] = entry['class_label']

    def split(self, val_volume, test_volume=None, seed=None):
        """按照标签分布均匀的方式划分数据集

        Args:
            val_volume: 验证集大小
            test_volume: 测试集大小，如果为None或0则不划分测试集
            seed: 随机种子

        Returns:
            如果test_volume为None或0，返回[训练集, 验证集]
            否则返回[训练集, 验证集, 测试集]
        """
        if isinstance(seed, int):
            generator = torch.Generator().manual_seed(seed)
            np.random.seed(seed)
        else:
            generator = torch.Generator()

        # 基本验证
        assert val_volume > 0, "val_volume must be greater than 0"
        assert val_volume < len(self.valid_entries), "val_volume must be less than the number of valid entries"

        total_samples = len(self.valid_entries)

        # 计算各子集的比例
        if test_volume is None or test_volume == 0:
            val_ratio = val_volume / total_samples
            ratios = [val_ratio, 1 - val_ratio]  # [val, train]
        else:
            assert test_volume > 0, "test_volume must be greater than 0"
            assert (val_volume + test_volume) < total_samples, "val_volume + test_volume must be less than the number of valid entries"
            val_ratio = val_volume / total_samples
            test_ratio = test_volume / total_samples
            ratios = [val_ratio, test_ratio, 1 - val_ratio - test_ratio]  # [val, test, train]

        # 获取所有唯一的类别
        unique_classes = self.index['class'].unique()

        # 为每个子集创建索引列表
        subset_indices = [[] for _ in ratios]

        # 对每个类别进行分层采样
        for class_label in unique_classes:
            # 获取当前类别的所有索引
            class_indices = np.where(self.index['class'] == class_label)[0]
            np.random.shuffle(class_indices)  # 随机打乱

            # 计算每个子集应获得的样本数
            cumsum = 0
            for i, ratio in enumerate(ratios):
                if i == len(ratios) - 1:  # 最后一个子集获得剩余的所有样本(训练集)
                    subset_size = len(class_indices) - cumsum
                else:
                    subset_size = int(np.round(len(class_indices) * ratio))

                # 分配索引
                subset_indices[i].extend(class_indices[cumsum:cumsum + subset_size])
                cumsum += subset_size

        # 对每个子集的索引进行排序
        for indices in subset_indices:
            indices.sort()

        subset_indices = [subset_indices[-1],] + subset_indices[:-1] # permute back to [train, val, <test>]

        # 创建Subset对象
        return [Subset(self, indices) for indices in subset_indices]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        entry = self.valid_entries[idx]
        data = self.load_data(entry)
        length = entry['length']

        # 创建注意力掩膜
        attn_mask = np.ones(length, dtype=bool)  # True表示需要mask

        # 处理稳定段范围
        start, end = entry['range_index']
        attn_mask[start:end] = False

        # 处理异常值范围
        if entry['has_abnormal_label'] and entry['abnormal_label']:
            for ab_start, ab_end in entry['abnormal_label']:
                attn_mask[ab_start:ab_end] = True

        # 处理缺失时间戳范围
        if entry['has_missing_timestamp'] and entry['missing_indices']:
            for miss_start, miss_end in entry['missing_indices']:
                attn_mask[miss_start:miss_end] = True

        # 转换为张量
        data_tensor = torch.FloatTensor(data).transpose(0, 1) # length as the 1st dimentsion
        attn_mask = torch.BoolTensor(attn_mask)
        label = torch.LongTensor(entry['class_label'])

        if not self.output_mask:
            attn_mask = None

        return data_tensor, None, attn_mask, label, entry


def classifier_collate_fn(batch: List[Tuple]) -> Tuple:
    """处理变长序列的批次整理函数"""
    # 获取批次中的最大长度
    max_len = max(x[0].size(0) for x in batch)

    # 准备批次数据
    batch_size = len(batch)
    feature_dim = batch[0][0].size(1)

    # 创建填充后的张量
    data = torch.zeros(batch_size, max_len, feature_dim)
    padding_masks = torch.ones(batch_size, max_len, dtype=torch.bool)
    attn_masks = torch.zeros(batch_size, max_len, dtype=torch.bool)

    labels = []
    entries = []

    # 填充数据和掩膜
    for i, (sample_data, _, sample_attn_mask, sample_label, sample_entry) in enumerate(batch):
        length = sample_data.size(0)
        data[i, :length, :] = sample_data
        padding_masks[i, :length] = False
        if sample_attn_mask is not None:
            attn_masks[i, :length] = sample_attn_mask
        labels.append(sample_label)
        entries.append(sample_entry)

    labels = torch.stack(labels)

    return data, padding_masks, attn_masks, labels, entries


class MaskGeneratorDataset(TimeSeriesDataset):
    """掩膜生成器模式数据集"""

    def __init__(
            self,
            dataset_info: dict,
            data_root: Path,
            global_maximum: Optional[List[float]] = None,
            preload: bool = True,
            validation_check: bool = True,
            abnormal_only: bool = False
    ):
        super().__init__(dataset_info, data_root, mode='mask_generator', global_maximum=global_maximum, preload=preload,validation_check=validation_check)
        self.build_index()
        if abnormal_only:
            self.valid_entries = [self.valid_entries[i] for i in self.index.index if
                                  self.index['has_abnormal_label'].loc[i]]
            print(f'Filtered dataset has {len(self.valid_entries)} entries which contains abnormal label')

    def build_index(self):
        """构建索引"""
        self.index = pd.DataFrame(columns=['has_abnormal_label', 'has_missing_timestamp'])
        for entry in self.valid_entries:
            self.index.loc[len(self.index)] = [entry['has_abnormal_label'], entry['has_missing_timestamp']]

    def split(self, val_volume, test_volume=None, seed=None):
        """按照异常标签和缺失时间戳分布均匀的方式划分数据集

        考虑has_abnormal_label和has_missing_timestamp两个属性的组合情况，
        确保每个子集中各组合的分布与原始数据集相似。
        如果某组合的数据量不满足最小划分要求，则将该组数据全部划分给训练集。

        Args:
            val_volume: 验证集大小
            test_volume: 测试集大小，如果为None或0则不划分测试集
            seed: 随机种子

        Returns:
            如果test_volume为None或0，返回[训练集, 验证集]
            否则返回[训练集, 验证集, 测试集]
        """
        if isinstance(seed, int):
            np.random.seed(seed)

        # 基本验证
        assert val_volume > 0, "val_volume must be greater than 0"
        assert val_volume < len(self.valid_entries), "val_volume must be less than the number of valid entries"

        total_samples = len(self.valid_entries)

        # 计算各子集的比例
        if test_volume is None or test_volume == 0:
            val_ratio = val_volume / total_samples
            ratios = [val_ratio, 1 - val_ratio]  # [val, train]
            min_group_size = 2  # 最小需要2个样本才能划分为2份
        else:
            assert test_volume > 0, "test_volume must be greater than 0"
            assert (val_volume + test_volume) < total_samples, "val_volume + test_volume must be less than the number of valid entries"
            val_ratio = val_volume / total_samples
            test_ratio = test_volume / total_samples
            ratios = [val_ratio, test_ratio, 1 - val_ratio - test_ratio]  # [val, test, train]
            min_group_size = 3  # 最小需要3个样本才能划分为3份

        # 为每个子集创建索引列表
        subset_indices = [[] for _ in ratios]

        # 获取所有可能的组合
        combinations = []
        for has_abnormal in [True, False]:
            for has_missing in [True, False]:
                combinations.append((has_abnormal, has_missing))

        # 对每个组合进行分层采样
        for has_abnormal, has_missing in combinations:
            # 获取当前组合的所有索引
            group_indices = np.where(
                (self.index['has_abnormal_label'] == has_abnormal) &
                (self.index['has_missing_timestamp'] == has_missing)
            )[0]

            # 如果该组合的数据量不满足最小划分要求，则全部划分给训练集
            if len(group_indices) < min_group_size:
                subset_indices[-1].extend(group_indices)
                continue

            # 随机打乱索引
            np.random.shuffle(group_indices)

            # 计算每个子集应获得的样本数
            cumsum = 0
            for i, ratio in enumerate(ratios):
                if i == len(ratios) - 1:  # 最后一个子集获得剩余的所有样本(训练集)
                    subset_size = len(group_indices) - cumsum
                else:
                    subset_size = int(np.round(len(group_indices) * ratio))

                # 分配索引
                subset_indices[i].extend(group_indices[cumsum:cumsum + subset_size])
                cumsum += subset_size

        # 对每个子集的索引进行排序
        for indices in subset_indices:
            indices.sort()

        subset_indices = [subset_indices[-1], ] + subset_indices[:-1]  # permute back to [train, val, <test>]

        # 创建Subset对象
        return [Subset(self, indices) for indices in subset_indices]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor]:
        entry = self.valid_entries[idx]
        data = self.load_data(entry)
        length = entry['length']

        # 创建注意力掩膜（仅包含缺失时间戳）
        attn_mask = np.zeros(length, dtype=bool)
        if entry['has_missing_timestamp'] and entry['missing_indices']:
            for start, end in entry['missing_indices']:
                attn_mask[start:end] = True

        # 创建异常值掩膜
        abnormal_mask = np.zeros(length, dtype=np.float32)
        if entry['has_abnormal_label'] and entry['abnormal_label']:
            for start, end in entry['abnormal_label']:
                abnormal_mask[start:end] = 1.0

        # 获取稳定段范围
        start, end = entry['range_index']

        # 转换为张量
        data_tensor = torch.tensor(data).transpose(0, 1) # length as the 1st dimentsion
        attn_mask = torch.tensor(attn_mask)
        start_idx = torch.tensor(start, dtype=torch.long)
        end_idx = torch.tensor(end, dtype=torch.long)
        abnormal_mask = torch.tensor(abnormal_mask)

        return data_tensor, None, attn_mask, start_idx, end_idx, abnormal_mask, entry


def mask_generator_collate_fn(batch: List[Tuple]) -> Tuple:
    """处理变长序列的批次整理函数"""
    # 获取批次中的最大长度
    max_len = max(x[0].size(0) for x in batch)

    # 准备批次数据
    batch_size = len(batch)
    feature_dim = batch[0][0].size(1)

    # 创建填充后的张量
    data = torch.zeros(batch_size, max_len, feature_dim)
    padding_masks = torch.ones(batch_size, max_len, dtype=torch.bool)
    attn_masks = torch.zeros(batch_size, max_len, dtype=torch.bool)

    start_indices = []
    end_indices = []
    abnormal_masks = torch.zeros(batch_size, max_len)

    entries = []

    # 填充数据和掩膜
    for i, (sample_data, _, sample_attn_mask, sample_start, sample_end, sample_abnormal_mask, sample_entry) in enumerate(batch):
        length = sample_data.size(0)
        data[i, :length, :] = sample_data
        padding_masks[i, :length] = False
        attn_masks[i, :length] = sample_attn_mask
        start_indices.append(sample_start)
        end_indices.append(sample_end)
        abnormal_masks[i, :length] = sample_abnormal_mask
        entries.append(sample_entry)

    start_indices = torch.stack(start_indices)
    end_indices = torch.stack(end_indices)

    return data, padding_masks, attn_masks, start_indices, end_indices, abnormal_masks, entries


class TS2VecDataset(TimeSeriesDataset):
    """TS2Vec模式数据集"""

    def __init__(
            self,
            dataset_info: dict,
            data_root: Path,
            global_maximum: Optional[List[float]] = None,
            preload: bool = True,
            validation_check: bool = True,
            length_range=None,
            max_volume=1e20,
    ):
        super().__init__(dataset_info, data_root, mode='ts2vec', global_maximum=global_maximum, preload=preload, validation_check=validation_check)
        if length_range is not None:
            assert len(length_range) == 2 and isinstance(length_range[0], int) and isinstance(length_range[1], int) and length_range[0] >= 0 and length_range[1] > 0

        valid_entries = []
        _vol = 0
        for entry in self.valid_entries:
            if _vol >= max_volume:
                break
            if length_range is not None:
                if length_range[0] <= entry['length'] <= length_range[1]:
                    valid_entries.append(entry)
                    _vol += 1
            else:
                valid_entries.append(entry)
                _vol += 1
        self.valid_entries = valid_entries

    def __getitem__(self, idx: int) -> torch.Tensor:
        entry = self.valid_entries[idx]
        data = self.load_data(entry)

        return torch.FloatTensor(data).transpose(0, 1), entry # length as the 1st dimentsion


def ts2vec_collate_fn(batch: List[Tuple]) -> Tuple:
    """处理变长序列的批次整理函数"""
    # 获取批次中的最大长度
    max_len = max(x[0].size(0) for x in batch)

    # 准备批次数据
    batch_size = len(batch)
    feature_dim = batch[0][0].size(1)

    # 创建填充后的张量
    data = torch.zeros(batch_size, max_len, feature_dim)
    entries = []

    # 填充数据和掩膜
    for i, (sample_data, sample_entry) in enumerate(batch):
        length = sample_data.size(0)
        data[i, :length, :] = sample_data
        entries.append(sample_entry)

    return data, entries


COLLATE_FN = {
    'classifier': classifier_collate_fn,
    'mask_generator': mask_generator_collate_fn,
    'ts2vec': ts2vec_collate_fn,
}


if __name__ == '__main__':
    import json
    data_root = Path(r"S:\Datasets\boring_record_orig")
    dataset_info = json.load(open(data_root / "dataset_info.json", 'r', encoding='utf-8'))

    # dataset = MaskGeneratorDataset(dataset_info, data_root, preload=False)
    dataset = TS2VecDataset(dataset_info, data_root, preload=True)

    # a = dataset.split(20, 50)
    # dataset.convert_csv(data_root / "csv")
    # dataset.convert_csv(data_root / "tsv", tsv=True)

    ii = 0
