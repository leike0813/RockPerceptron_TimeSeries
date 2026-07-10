from pathlib import Path
import warnings
import numpy as np
from tqdm import tqdm


class BaseDataProvider:
    def __init__(self, dataset_info, data_root):
        self.data_count = 0
        self.metadata = dataset_info['metadata']
        self.entries = dataset_info['entries']
        self.data_root = data_root
        self.data_container = {}

        self.valid_data_paths = self._data_check()

    def __len__(self) -> int:
        return self.data_count

    def _data_check(self):
        valid = {}
        missing = []
        for entry in tqdm(self.entries, desc='Validating data entries...'):
            data_path = Path(entry['data_path'])
            if not data_path.is_absolute():
                data_path = self.data_root / data_path

            if not data_path.is_file():
                missing.append(entry['data_path'])
            else:
                valid[entry['data_path']] = data_path

        if len(valid) == 0:
            raise FileNotFoundError("No valid data")

        if missing:
            warnings.warn(f"Missing data: {missing}")

        return valid


class MemoryDataProvider(BaseDataProvider):
    def __init__(self, dataset_info, data_root):
        super().__init__(dataset_info, data_root)
        self._preload_data()

    def _preload_data(self):
        try:
            for entry_path, data_path in tqdm(self.valid_data_paths.items(), desc='Pre-loading data entries...'):
                self.data_container[entry_path] = np.load(data_path)
                self.data_count += 1
        except Exception as e:
            warnings.warn(f"Failed to load data: {entry_path}")
        finally:
            print(f'{self.data_count} entries have been pre-loaded to memory')

    def __getitem__(self, item):
        return self.data_container[item]


class StorageDataProvider(BaseDataProvider):
    def __init__(self, dataset_info, data_root):
        super().__init__(dataset_info, data_root)
        self.data_count = len(self.valid_data_paths)

    def __getitem__(self, item):
        return np.load(self.valid_data_paths[item])