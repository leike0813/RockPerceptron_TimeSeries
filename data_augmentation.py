from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import torch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from scipy.interpolate import CubicSpline
from utils import fetch_time_series


def mix_samples(samples):
    num_samples = len(samples)
    if num_samples < 2:
        return None

    selected_samples = np.random.choice(samples, size=np.random.randint(2, min(5, num_samples) + 1), replace=False)

    start_lengths = [s['stable_start'] for s in selected_samples]
    end_lengths = [s['stable_end'] for s in selected_samples]
    stable_lengths = [end - start for start, end in zip(start_lengths, end_lengths)]

    max_start_length = max(start_lengths)
    max_stable_length = max(stable_lengths)
    max_end_length = max(len(s['time_series']) - end for s, end in zip(selected_samples, end_lengths))

    resampled_samples = []
    for s, start, end in zip(selected_samples, start_lengths, end_lengths):
        ts = s['time_series']
        start_segment = CubicSpline(np.arange(start), ts[:start])(np.linspace(0, start - 1, max_start_length))
        stable_segment = CubicSpline(np.arange(start, end), ts[start:end])(
            np.linspace(start, end - 1, max_stable_length))
        end_segment = CubicSpline(np.arange(end, len(ts)), ts[end:])(np.linspace(end, len(ts) - 1, max_end_length))

        resampled_samples.append(np.concatenate([start_segment, stable_segment, end_segment]))

    weights = np.random.dirichlet(np.ones(len(resampled_samples)))
    new_sample = sum(w * rs for w, rs in zip(weights, resampled_samples))

    return new_sample


def apply_jitter(sample, jitter_factor=0.05):
    jittered_positions = np.random.rand(len(sample)) < jitter_factor
    sample[jittered_positions] += np.random.normal(0, 0.1, size=np.sum(jittered_positions))
    return sample, jittered_positions


def add_gaussian_noise(sample, noise_level=0.01):
    return sample + np.random.normal(0, noise_level, size=sample.shape)


def augment_data(
        k=5, _lambda=0.5,
        sample_info_path='/samples/sample_info.xlsx',
        database_uri='mysql+pymysql://user:password@localhost/dbname',
        output_fld='/samples/augmented'
):
    engine = create_engine(database_uri)
    Session = sessionmaker(bind=engine)
    session = Session()

    sample_info_df = pd.read_excel(sample_info_path, sheet_name='Sheet1')

    rock_grade_counts = sample_info_df['rock_grade'].value_counts().sort_index()

    # 计算增强后的样本目标数量
    total_samples = len(sample_info_df)
    target_total_samples = total_samples * k

    # 计算生成样本数量
    orig_counts = np.array(rock_grade_counts)
    uniform_count = target_total_samples // len(rock_grade_counts)
    target_counts = (1 - _lambda) * orig_counts + _lambda * uniform_count
    target_counts = target_counts.astype(int)

    # 用于存储生成的样本
    augmented_samples = []

    for rock_grade in rock_grade_counts.index:
        samples = []
        rock_samples = sample_info_df[sample_info_df['rock_grade'] == rock_grade]

        for _, row in rock_samples.iterrows():
            tbm_id = row['tbm_id']
            start_time = row['start_time']
            end_time = row['end_time']
            stable_start = row['start_idx']
            stable_end = row['end_idx']

            # Fetch time series data
            time_series = fetch_time_series(session, tbm_id, start_time, end_time)

            samples.append({
                'time_series': time_series,
                'stable_start': stable_start,
                'stable_end': stable_end
            })

        num_to_generate = target_counts[rock_grade] - len(samples)

        for _ in range(num_to_generate):
            mixed_sample = mix_samples(samples)
            if mixed_sample is None:
                continue

            jittered_sample, jittered_positions = apply_jitter(mixed_sample)
            noised_sample = add_gaussian_noise(jittered_sample)

            augmented_samples.append(noised_sample)

    # Save augmented and original samples as .pt files
    sample_counter = 0
    for sample in augmented_samples:
        tensor_sample = torch.tensor(sample)
        torch.save(tensor_sample, Path(output_fld) / f'augmented_sample_{sample_counter}.pt')
        sample_counter += 1

    session.close()


def main():
    parser = argparse.ArgumentParser('Data augmentation script for RockPerceptron')
    parser.add_argument('--sample-info-path', type=str, required=True, help='path to sample info file')
    parser.add_argument('--database-uri', type=str, required=True, help="URI for database connection")
    parser.add_argument('--multiplication-factor', type=int, default=5, help='sample multiplication factor')
    parser.add_argument('--balance-factor', type=float, default=0.5, help='class balance factor for rock grades')
    parser.add_argument('--output-fld', type=str, required=True, help='output path')

    args, unparsed = parser.parse_known_args()

    augment_data(
        k=args.multiplication_factor,
        _lambda=args.balance_factor,
        sample_info_path=args.sample_info_path,
        database_uri=args.database_uri,
        output_fld=args.output_fld,
    )



if __name__ == '__main__':
    main()


