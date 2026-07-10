import pandas as pd
import numpy as np
from pathlib import Path
import tqdm
import json
import os
from datetime import datetime, timedelta
import matplotlib.pyplot as plt


DATA_STRUCTURE = {
    'metadata': {
        'tbm_id': int,
        'start_time': str,
        'end_time': str,
        'data_volume': int,
        'max_length': int,
        'global_statistics': dict,
        'data_order': list,
        'rock_class_label': dict,
        'rock_UCS_label': dict,
        'rock_KV_label': dict
    },
    'entries': [
        {
            'name': str,
            'length': int,
            'data_path': str,
            'class_label': list,
            'statistics': dict,
            'has_range_info': bool,
            'has_abnormal_label': bool,
            'has_missing_timestamp': bool,
            'range_index': None or list,
            'abnormal_label': None or list,
            'missing_indices': None or list,
        }
    ]
}

SETTING = {
    'data_order': ['Rotation Speed', 'Torque', 'Total Thrust', 'Penetration Rate'],
    'rock_class_label': {0: 'II', 1: 'IIIa', 2: 'IIIb', 3: 'IV', 4: 'V'},
    'rock_UCS_label': {0: [0, 50], 1: [50, 65], 2: [65, 75], 3: [75, 85], 4: [85, 95], 5: [95, 105], 6: [105, 120], 7: [120, 180]},
    'rock_KV_label': {0: [0, 0.35], 1: [0.35, 0.45], 2: [0.45, 0.55], 3: [0.55, 0.65], 4: [0.65, 1]}
}
SHEET_FORMAT = {
    'feature_colunms': ['刀盘转速', '刀盘扭矩', '推力', '贯入度'],
    'data_name_column': '循环编号',
    'rock_class_column': '围岩等级',
    'rock_UCS_column': 'UCS',
    'rock_KV_column': 'Kv'
}

def check_timestamps(time_series):
    """检查时间戳是否连续，返回缺失的时间戳范围

    Args:
        time_series: 时间戳序列

    Returns:
        missing_ranges: 缺失时间戳的范围列表，每个范围为[start, end)
        total_length: 完整时间序列的长度
    """
    time_series = pd.to_datetime(time_series)
    expected_times = pd.date_range(start=time_series.iloc[0],
                                 end=time_series.iloc[-1],
                                 freq='S')

    missing_times = expected_times.difference(time_series)
    missing_ranges = []

    if len(missing_times) > 0:
        idx_added = 0
        current_idx = 0
        range_start = None

        for expected_time in expected_times:
            if expected_time != time_series.iloc[current_idx - idx_added]:
                if range_start is None:
                    range_start = current_idx
                idx_added += 1
            elif range_start is not None:
                missing_ranges.append([range_start, current_idx])
                range_start = None
            current_idx += 1

        # 处理最后一个范围
        if range_start is not None:
            missing_ranges.append([range_start, current_idx])

    return missing_ranges, len(expected_times)

def calculate_statistics(data, missing_ranges=None, abnormal_label=None):
    """计算数据的统计信息，排除缺失时间戳和异常标签覆盖的区域。

    Args:
        data (numpy.ndarray): 输入数据数组，形状为 (features, timestamps)
        missing_ranges (list, optional): 缺失时间戳的范围列表，每个元素为 [start, end] 形式
        abnormal_label (list, optional): 异常值的范围列表，每个元素为 [start, end] 形式

    Returns:
        dict: 包含以下统计信息的字典：
            - max_Rotation Speed: 刀盘转速最大值
            - max_Torque: 刀盘扭矩最大值
            - max_Total Thrust: 总推力最大值
            - max_Penetration Rate: 贯入度最大值

    Note:
        - missing_ranges 和 abnormal_label 中的区间都是半开半闭的 [start, end)
        - 计算统计信息时会自动排除这些区间内的数据
    """
    # 创建完整的mask
    full_mask = np.zeros((data.shape[1],), dtype=bool)

    # 添加缺失时间戳区域
    if missing_ranges is not None:
        for start, end in missing_ranges:
            full_mask[start:end] = True

    # 添加异常标签区域
    if abnormal_label is not None:
        for start, end in abnormal_label:
            full_mask[start:end] = True

    # 应用完整的mask
    if np.any(full_mask):
        valid_data = np.ma.array(data, mask=np.tile(full_mask.reshape(1, -1), (4, 1)))
    else:
        valid_data = data

    stats = {}
    feature_names = ['Rotation Speed', 'Torque', 'Total Thrust', 'Penetration Rate']

    for i, name in enumerate(feature_names):
        stats[f'max_{name}'] = float(np.max(valid_data[i]))

    return stats


def preprocess_tbm_data(data_path, output_path, label_file=None, setting=SETTING, sheet_format=SHEET_FORMAT, path_type='relative'):
    """预处理TBM数据

    Args:
        data_path: 原始数据根目录
        output_path: 输出目录
        label_file: 标签数据文件路径
        setting: 数据处理设置，包含标签定义等
        sheet_format: 数据表格式定义，包含列名映射等
        path_type: 数据路径类型，'absolute'或'relative'
    """
    data_path = Path(data_path)
    output_path = Path(output_path)
    data_dir = output_path / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)

    # 初始化输出数据结构
    output_data = {
        'metadata': {
            'tbm_id': 5,  # 假设TBM ID为5
            'start_time': None,
            'end_time': None,
            'data_volume': 0,
            'max_length': 0,
            'global_statistics': {},
            'data_order': setting['data_order'],
            'rock_class_label': setting['rock_class_label'],
            'rock_UCS_label': setting['rock_UCS_label'],
            'rock_KV_label': setting['rock_KV_label']
        },
        'entries': []
    }

    # 用于全局统计的列表
    all_data = []
    all_times = []
    all_masks = []  # 用于收集所有样本的mask
    all_mask_lengths = []  # 用于记录每个样本的长度，以便正确合并abnormal_label

    # 遍历所有Excel文件
    excel_files = list(data_path.glob('**/*.xlsx'))
    for excel_file in tqdm.tqdm(excel_files):
        if excel_file.stem.startswith('$'):
            continue
        try:
            alias = excel_file.stem.replace('循环 (', 'cycle_').rstrip(')')

            df = pd.read_excel(excel_file)

            # 1. 检查时间戳
            missing_ranges, total_length = check_timestamps(df['时间'])

            # 2. 提取数据
            feature_columns = sheet_format['feature_colunms']  # 使用sheet_format中定义的列名
            data = df[feature_columns].values.T  # 转置为(4, L)形状

            # 处理缺失时间戳
            if missing_ranges:
                # 创建带有缺失值的数组
                full_data = np.zeros((4, total_length))

                # 填充已知数据
                current_idx = 0
                for i in range(total_length):
                    is_missing = any(start <= i < end for start, end in missing_ranges)
                    if not is_missing:
                        full_data[:, i] = data[:, current_idx]
                        current_idx += 1

                data = full_data

            # 3. 检查稳定段信息
            has_range_info = '稳定段起点' in df.columns and '稳定段终点' in df.columns
            if has_range_info:
                range_start = int(df['稳定段起点'].iloc[0]) - 1
                range_end = int(df['稳定段终点'].iloc[0]) - 1
                range_index = [range_start, range_end]
            else:
                range_index = None

            # 4. 检查异常值标签
            has_abnormal_label = '异常值起点' in df.columns and '异常值终点' in df.columns
            if has_abnormal_label:
                abnormal_starts = df['异常值起点'].dropna().astype(int) - 1
                abnormal_ends = df['异常值终点'].dropna().astype(int) - 1
                if len(abnormal_starts) > 0:
                    abnormal_label = [[start, end] for start, end in zip(abnormal_starts, abnormal_ends)]
                else:
                    abnormal_label = None
                    has_abnormal_label = False
            else:
                abnormal_label = None

            # 5. 计算统计信息
            statistics = calculate_statistics(data, missing_ranges, abnormal_label)

            # 保存数据和掩膜
            data_filename = f"{alias}_data.npy"
            np.save(data_dir / data_filename, data)

            # 从标签文件中获取对应的标签
            class_label = [0, 0, 0]  # 默认标签

            if label_file:
                try:
                    label_df = pd.read_excel(label_file)
                    data_name_col = sheet_format['data_name_column']
                    rock_class_col = sheet_format['rock_class_column']
                    rock_UCS_col = sheet_format['rock_UCS_column']
                    rock_KV_col = sheet_format['rock_KV_column']

                    # 查找匹配的行
                    label_row = label_df[label_df[data_name_col] == excel_file.stem]

                    if len(label_row) > 0:
                        # 获取岩石类别标签
                        rock_class_value = label_row[rock_class_col].values[0]
                        rock_class_label = None
                        for label, value in setting['rock_class_label'].items():
                            if value == rock_class_value:
                                rock_class_label = label
                                break
                        if rock_class_label is None:
                            print(f"警告: 岩石类别值 {rock_class_value} 在设置中未定义，使用默认值0")
                            rock_class_label = 0

                        # 获取UCS标签
                        UCS_value = label_row[rock_UCS_col].values[0]
                        UCS_label = None
                        for label, (min_val, max_val) in setting['rock_UCS_label'].items():
                            if min_val <= UCS_value < max_val:
                                UCS_label = label
                                break
                        if UCS_label is None:
                            print(f"警告: UCS值 {UCS_value} 不在任何定义的区间内，使用默认值0")
                            UCS_label = 0

                        # 获取KV标签
                        KV_value = label_row[rock_KV_col].values[0]
                        KV_label = None
                        for label, (min_val, max_val) in setting['rock_KV_label'].items():
                            if min_val <= KV_value < max_val:
                                KV_label = label
                                break
                        if KV_label is None:
                            print(f"警告: KV值 {KV_value} 不在任何定义的区间内，使用默认值0")
                            KV_label = 0

                        class_label = [rock_class_label, UCS_label, KV_label]
                except Exception as e:
                    print(f"处理标签文件时出错: {e}")

            # 创建条目
            entry = {
                'name': alias,
                'length': total_length,
                'data_path': str(data_dir / data_filename) if path_type == 'absolute' else f"data/{data_filename}",
                'class_label': class_label,
                'statistics': statistics,
                'has_range_info': has_range_info,
                'has_abnormal_label': has_abnormal_label,
                'has_missing_timestamp': bool(missing_ranges),
                'range_index': range_index,
                'abnormal_label': abnormal_label,
                'missing_indices': missing_ranges if missing_ranges else None
            }

            output_data['entries'].append(entry)

            # 准备mask用于全局统计
            current_mask = np.zeros(data.shape[1], dtype=bool)
            if missing_ranges:
                for start, end in missing_ranges:
                    current_mask[start:end] = True
            if abnormal_label is not None:
                for start, end in abnormal_label:
                    current_mask[start:end] = True

            # 更新全局统计信息
            all_data.append(data)
            all_times.extend(pd.to_datetime(df['时间']))
            all_masks.append(current_mask)

        except Exception as e:
            print(f"Error processing file {excel_file}: {str(e)}")
            continue

    # 更新元数据
    if all_times:
        output_data['metadata']['start_time'] = min(all_times).strftime('%Y-%m-%d %H:%M:%S')
        output_data['metadata']['end_time'] = max(all_times).strftime('%Y-%m-%d %H:%M:%S')

    output_data['metadata']['data_volume'] = len(output_data['entries'])
    output_data['metadata']['max_length'] = max(entry['length'] for entry in output_data['entries'])

    # 计算全局统计信息
    all_data = np.concatenate(all_data, axis=1)
    global_mask = np.concatenate(all_masks)

    # 将全局掩码转换为缺失范围
    global_missing_ranges = []
    mask_start = None
    for i, m in enumerate(global_mask):
        if m and mask_start is None:
            mask_start = i
        elif not m and mask_start is not None:
            global_missing_ranges.append([mask_start, i])
            mask_start = None
    if mask_start is not None:
        global_missing_ranges.append([mask_start, len(global_mask)])

    output_data['metadata']['global_statistics'] = calculate_statistics(all_data, missing_ranges=global_missing_ranges)

    # 绘制统计图表
    def plot_statistics(entries):
        """绘制每个样本的统计值柱状图，每种数据类型一张图，每100个样本一个子图"""
        # 获取所有样本名称和统计值
        names = [entry['name'].lstrip('cycle_') for entry in entries]
        features = ['Rotation Speed', 'Torque', 'Total Thrust', 'Penetration Rate']

        # 每个特征绘制一张独立的图
        for feature_idx, feature in enumerate(features):
            values = [entry['statistics'][f'max_{feature}'] for entry in entries]

            # 计算异常值阈值
            mean_val = np.mean(values)
            std_val = np.std(values)
            threshold = mean_val + 2 * std_val

            # 计算需要多少个子图（每100个样本一个子图）
            samples_per_subplot = 100
            num_subplots = (len(values) + samples_per_subplot - 1) // samples_per_subplot

            # 计算子图布局（尽量接近正方形布局）
            subplot_cols = int(np.ceil(np.sqrt(num_subplots)))
            subplot_rows = int(np.ceil(num_subplots / subplot_cols))

            # 创建一个新的图
            fig, axes = plt.subplots(subplot_rows, subplot_cols,
                                     figsize=(5 * subplot_cols, 4 * subplot_rows),
                                     dpi=300)
            fig.suptitle(f'{feature} Maximum Values', fontsize=16)

            # 如果只有一个子图，确保axes是可索引的
            if num_subplots == 1:
                axes = np.array([axes])

            # 将axes转换为一维数组以便于索引
            if subplot_rows > 1 and subplot_cols > 1:
                axes = axes.flatten()

            # 为每个子图绘制数据
            for subplot_idx in range(num_subplots):
                start_idx = subplot_idx * samples_per_subplot
                end_idx = min(start_idx + samples_per_subplot, len(values))

                # 当前子图的数据
                subplot_values = values[start_idx:end_idx]
                subplot_names = names[start_idx:end_idx]

                # 获取当前子图
                ax = axes[subplot_idx]

                # 创建柱状图
                bars = ax.bar(range(len(subplot_values)), subplot_values)

                # 设置标题和标签
                ax.set_title(f'Samples {start_idx+1}-{end_idx}')
                ax.set_xlabel('Sample No.')
                ax.set_ylabel('Maximum Value')

                # 添加网格
                ax.grid(True, linestyle='--', alpha=0.7)

                # 旋转x轴标签防止重叠
                ax.tick_params(axis='x', rotation=90, labelsize=4)

                # 设置x轴刻度
                ax.set_xticks(range(len(subplot_values)))
                ax.set_xticklabels(subplot_names)

                # 为异常值添加红色标记
                for i, v in enumerate(subplot_values):
                    if v > threshold:
                        bars[i].set_color('red')
                        ax.text(i, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8)

            # 隐藏空白子图
            for i in range(num_subplots, len(axes)):
                if i < len(axes):
                    axes[i].set_visible(False)

            # 调整布局
            plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为顶部的总标题留出空间

            # 保存图像
            output_dir = Path(output_path) / 'statistics'
            output_dir.mkdir(exist_ok=True)
            plt.savefig(output_dir / f'{feature.replace(" ", "_")}_statistics.png')
            plt.close()

        print(f"统计图表已保存至 {output_path}/statistics 目录")

    # 保存输出数据
    with open(output_path / 'dataset_info.json', 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    # 绘制每个样本的曲线图
    def plot_sample_curves(entry, data_dir):
        """为每个样本绘制归一化的多特征曲线图，包含缺失时间戳、稳定段和异常值标记。

        Args:
            entry (dict): 数据条目字典，包含以下键：
                - name: 样本名称
                - data_path: 数据文件路径
                - has_missing_timestamp: 是否有缺失时间戳
                - missing_indices: 缺失时间戳的索引范围列表
                - stable_ranges: 稳定段的索引范围列表（可选）
                - abnormal_ranges: 异常值的索引范围列表（可选）
            data_dir (Path): 数据文件所在目录

        Notes:
            - 所有特征数据都会被归一化到[0,1]区间
            - 缺失时间戳区域用灰色标记
            - 稳定段区域用绿色标记
            - 异常值区域用红色标记
            - 图表将保存为PNG格式，包含图例
        """
        # 加载数据
        data = np.load(Path(data_dir) / entry['data_path'].split('/')[-1])

        features = ['Rotation Speed', 'Torque', 'Total Thrust', 'Penetration Rate']
        colors = ['blue', 'red', 'green', 'purple']  # 为每个特征指定不同的颜色

        # 创建图表
        plt.figure(figsize=(15, 8), dpi=300)

        # 对数据进行归一化处理
        normalized_data = []
        for feature_data in data:
            min_val = np.min(feature_data)
            max_val = np.max(feature_data)
            normalized = (feature_data - min_val) / (max_val - min_val)
            normalized_data.append(normalized)

        time_points = np.arange(len(data[0]))

        # 绘制每个特征的曲线
        for idx, (feature, color, norm_data) in enumerate(zip(features, colors, normalized_data)):
            plt.plot(time_points, norm_data, label=feature, color=color, alpha=0.7)

        # 标记缺失时间戳区域（如果有）
        if entry['has_missing_timestamp'] and entry['missing_indices']:
            for start, end in entry['missing_indices']:
                plt.axvspan(start, end, color='gray', alpha=0.2,
                           label='_' if plt.gca().get_legend() is not None else 'Missing Timestamps')

        # 标记稳定段区域（如果有）
        if entry['has_range_info'] and entry['range_index']:
            start, end = entry['range_index']
            plt.axvspan(start, end, color='green', alpha=0.2,
                       label='_' if plt.gca().get_legend() is not None else 'Stable Segments')

        # 标记异常值区域（如果有）
        if entry['has_abnormal_label'] and entry['abnormal_label']:
            for start, end in entry['abnormal_label']:
                plt.axvspan(start, end, color='red', alpha=0.2,
                           label='_' if plt.gca().get_legend() is not None else 'Abnormal Segments')

        # 设置标题和标签
        plt.title(f"Sample: {entry['name']}", fontsize=14)
        plt.xlabel('Time Point', fontsize=12)
        plt.ylabel('Normalized Value', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)

        # 添加图例
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))  # 去除重复的图例项
        plt.legend(by_label.values(), by_label.keys(),
                  loc='center left', bbox_to_anchor=(1, 0.5))

        # 调整布局以适应图例
        plt.tight_layout()

        # 保存图像
        curves_dir = Path(output_path) / 'sample_curves'
        curves_dir.mkdir(exist_ok=True)
        plt.savefig(curves_dir / f"{entry['name']}_curves.png",
                   bbox_inches='tight')  # 确保图例不被裁剪
        plt.close()

    # 显示统计图表
    plot_statistics(output_data['entries'])

    # 绘制每个样本的曲线图
    print("正在生成样本曲线图...")
    for entry in tqdm.tqdm(output_data['entries']):
        plot_sample_curves(entry, data_dir)
    print(f"样本曲线图已保存至 {output_path}/sample_curves 目录")

    return output_data

if __name__ == '__main__':
    data_path = Path(r"D:\工作资料\数据\XE-TBM5掘进数据_整理\稳定段起点标记样本")
    output_path = Path(r"S:\Datasets\tbm5_boring_record")
    label_file = Path(r"D:\工作资料\数据\XE-TBM5掘进数据_整理\最终数据.xlsx")
    preprocess_tbm_data(data_path, output_path, label_file=label_file, path_type='relative')
