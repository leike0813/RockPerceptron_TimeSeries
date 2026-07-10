import json
from pathlib import Path

from data.time_series_dataset import ClassifierDataset, MaskGeneratorDataset, TS2VecDataset
from data.handmade_feature_datamodule import HandmadeFeatureDataset


def build_test_sub_dataset(dataset_class, dataset_info_path, data_root, output_filename, val_volume, test_volume, seed, **dataset_kwargs):
    data_root = Path(data_root)
    dataset_info = json.load(open(dataset_info_path, 'r', encoding='utf-8'))
    dataset = dataset_class(dataset_info, data_root, preload=False, **dataset_kwargs)
    splited_datasets = dataset.split(val_volume, test_volume, seed)
    test_dataset = splited_datasets[-1]

    metadata = dataset_info['metadata']
    data_volume = 0
    new_entries = []

    for data in test_dataset:
        entry = data[-1]
        new_entries.append(entry)
        data_volume += 1

    metadata['data_volume'] = data_volume
    _comments = f"Created from {Path(dataset_info_path).as_posix()}\nParameters:\n\tval_volume: {val_volume}\n\ttest_volume: {test_volume}\n\tseed: {seed}"
    metadata['comments'] = metadata['comments'] + '\n' + _comments if metadata['comments'] is not None else _comments

    dataset_info['metadata'] = metadata
    dataset_info['entries'] = new_entries

    with open(data_root / output_filename, 'w', encoding='utf-8') as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    build_test_sub_dataset(
        ClassifierDataset,
        r"S:\Datasets\boring_record_annotated\feature_dataset_info_D512_sparse60.json",
        r"S:\Datasets\boring_record_annotated",
        "feature_test_dataset_v20t50s33_D512_sparse60.json",
        20,
        50,
        33,
        global_maximum=1.0
    )