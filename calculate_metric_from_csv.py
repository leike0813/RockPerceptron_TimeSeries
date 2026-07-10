import os
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torchmetrics.classification import MulticlassF1Score, MulticlassAUROC, MulticlassConfusionMatrix, MulticlassROC
from lightning_framework.metrics.custom_metrics import CustomWeightedCohenKappa

def load_data(filepath):
    df = pd.read_csv(filepath)

    grade_prob = df[[f'Grade_{i}' for i in range(5)]].to_numpy()
    ucs_prob = df[[f'UCS_{i}' for i in range(8)]].to_numpy()
    kv_prob = df[[f'KV_{i}' for i in range(5)]].to_numpy()

    grade_label = df['Grade_Label'].to_numpy()
    ucs_label = df['UCS_Label'].to_numpy()
    kv_label = df['KV_Label'].to_numpy()

    grade_prob = torch.FloatTensor(grade_prob)
    ucs_prob = torch.FloatTensor(ucs_prob)
    kv_prob = torch.FloatTensor(kv_prob)

    grade_label = torch.LongTensor(grade_label)
    ucs_label = torch.LongTensor(ucs_label)
    kv_label = torch.LongTensor(kv_label)

    return grade_prob, ucs_prob, kv_prob, grade_label, ucs_label, kv_label

def calculate_metric_single_task(num_classes, weights, prob, label):
    f1_metric = MulticlassF1Score(num_classes=num_classes, average=None)
    roc_metric = MulticlassROC(num_classes=num_classes, thresholds=1000)
    cm_metric = MulticlassConfusionMatrix(num_classes=num_classes)
    kappa_metric =  CustomWeightedCohenKappa(num_classes=num_classes, weights=weights)
    class_count = [(label == i).to(float).sum().item() for i in range(num_classes)]
    f1 = f1_metric(prob, label)
    roc = roc_metric(prob, label)
    cm = cm_metric(prob, label)
    kappa = kappa_metric(prob, label)
    f1_weighted = np.average(f1, weights=class_count)

    cm_df = pd.DataFrame(columns=[*[f'Pred {i}' for i in range(num_classes)]], data=cm.numpy())
    roc_df = pd.DataFrame(columns=[*(['Threshold', ] + [f'FPR {i}' for i in range(num_classes)] + [f'TPR {i}' for i in range(num_classes)])],
                                data=torch.cat([roc[2].unsqueeze(-1), roc[0].transpose(0, 1), roc[1].transpose(0, 1)], dim=-1).numpy())

    return kappa.item(), f1_weighted, cm_df, roc_df

def calculate_metrics(model_name, grade_prob, ucs_prob, kv_prob, grade_label, ucs_label, kv_label):
    grade_kappa, grade_f1_weighted, grade_cm_df, grade_roc_df = calculate_metric_single_task(5, [0, 1, 2, 3, 4], grade_prob, grade_label)
    ucs_kappa, ucs_f1_weighted, ucs_cm_df, ucs_roc_df = calculate_metric_single_task(8, [25, 57.5, 70, 80, 90, 100, 112.5, 150], ucs_prob, ucs_label)
    kv_kappa, kv_f1_weighted, kv_cm_df, kv_roc_df = calculate_metric_single_task(5, [0.175, 0.4, 0.5, 0.6, 0.825], kv_prob, kv_label)

    metric_df = pd.DataFrame(columns=[
        'Model Name',
        *[f'{cat} {met}' for cat in ['Grade', 'UCS', 'KV'] for met in ['Kappa', 'F1 Weighted']],
    ], data=[[model_name, grade_kappa, grade_f1_weighted, ucs_kappa, ucs_f1_weighted, kv_kappa,
              kv_f1_weighted]])
    return metric_df, grade_cm_df, grade_roc_df, ucs_cm_df, ucs_roc_df, kv_cm_df, kv_roc_df

def calcumate_metrics_per_class(filepath):
    df = pd.read_csv(filepath)

    grouped = df.groupby('Grade_Label')
    metrics = {}
    for key, group in grouped:
        ucs_prob = torch.FloatTensor(group[[f'UCS_{i}' for i in range(8)]].to_numpy())
        kv_prob = torch.FloatTensor(group[[f'KV_{i}' for i in range(5)]].to_numpy())
        ucs_label = torch.LongTensor(group['UCS_Label'].to_numpy())
        kv_label = torch.LongTensor(group['KV_Label'].to_numpy())

        ucs_kappa, ucs_f1_weighted, ucs_cm_df, ucs_roc_df = calculate_metric_single_task(8, [25, 57.5, 70, 80, 90, 100,
                                                                                             112.5, 150], ucs_prob, ucs_label)
        kv_kappa, kv_f1_weighted, kv_cm_df, kv_roc_df = calculate_metric_single_task(5, [0.175, 0.4, 0.5, 0.6, 0.825],
                                                                                     kv_prob, kv_label)

        metrics[key] = {'ucs': [ucs_kappa, ucs_f1_weighted, ucs_cm_df, ucs_roc_df],
                        'kv': [kv_kappa, kv_f1_weighted, kv_cm_df, kv_roc_df]}

    return metrics


def batch_calculate(model_dict, output_fld):
    output_fld = Path(output_fld)

    sum_cm_dfs = {}
    sum_roc_dfs = {}
    for idx, (model_name, filepath) in enumerate(model_dict.items()):
        grade_prob, ucs_prob, kv_prob, grade_label, ucs_label, kv_label = load_data(filepath)
        metric_df, grade_cm_df, grade_roc_df, ucs_cm_df, ucs_roc_df, kv_cm_df, kv_roc_df = calculate_metrics(model_name, grade_prob, ucs_prob, kv_prob, grade_label, ucs_label, kv_label)

        if idx == 0:
            sum_metric_df = metric_df
        else:
            sum_metric_df = pd.concat([sum_metric_df, metric_df], ignore_index=True)

        sum_cm_dfs[f'{model_name}_Grade'] = grade_cm_df
        sum_cm_dfs[f'{model_name}_UCS'] = ucs_cm_df
        sum_cm_dfs[f'{model_name}_KV'] = kv_cm_df
        sum_roc_dfs[f'{model_name}_Grade'] = grade_roc_df
        sum_roc_dfs[f'{model_name}_UCS'] = ucs_roc_df
        sum_roc_dfs[f'{model_name}_KV'] = kv_roc_df

    if not output_fld.exists():
        os.makedirs(output_fld)
    elif output_fld.is_file():
        raise ValueError(f'Output path {output_fld} is a file')

    sum_metric_df.to_csv(output_fld / 'metrics.csv', index=False)
    with pd.ExcelWriter(output_fld / 'confusion_matrice.xlsx') as writer:
        for key, df in sum_cm_dfs.items():
            df.to_excel(writer, sheet_name=key)

    with pd.ExcelWriter(output_fld / 'roc_curves.xlsx') as writer:
        for key, df in sum_roc_dfs.items():
            df.to_excel(writer, sheet_name=key)


if __name__ == '__main__':
    # data_path = 'contrasive_analysis/svm_tbm_predictions.csv'
    # # data_path = r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L6.csv"
    #
    # grade_prob, ucs_prob, kv_prob, grade_label, ucs_label, kv_label = load_data(data_path)
    # calculate_metrics('SVM', grade_prob, ucs_prob, kv_prob, grade_label, ucs_label, kv_label)



    model_dict = {
        'Transformer_D512_L6': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L6.csv",
        'Transformer_D256_L6': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D256_L6.csv",
        'Transformer_D128_L6': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D128_L6.csv",
        'Transformer_D512_L2': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L2.csv",
        'Transformer_D512_L4': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L4.csv",
        'Transformer_D512_L8': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L8.csv",
        'Transformer_D512_L10': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L10.csv",
        'Transformer_D512_L6_SPARSE2': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L6_SPARSE2.csv",
        'Transformer_D512_L6_SPARSE5': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L6_SPARSE5.csv",
        'Transformer_D512_L6_SPARSE10': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L6_SPARSE10.csv",
        'Transformer_D512_L6_SPARSE30': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L6_SPARSE30.csv",
        'Transformer_D512_L6_SPARSE60': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L6_SPARSE60.csv",
        'LSTM_D512_MR4_L2': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\LSTM_RockPerceptron_D512_MR4_L2.csv",
        'LSTM_D512_MR2_L3': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\LSTM_RockPerceptron_D512_MR2_L3.csv",
        'TCN_D512_L12': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\TCN_RockPerceptron_D512_L12.csv",
        'MLP_D1024_L2': r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\MLP_RockPerceptron_D1024_L2.csv",
        'SVM': 'contrasive_analysis/svm_tbm_predictions.csv',
        'Random Forest': 'contrasive_analysis/random_forest_tbm_predictions.csv',
        'XGBoost': 'contrasive_analysis/xgboost_tbm_predictions.csv',
        'Logistic Regression': 'contrasive_analysis/logistic_regression_tbm_predictions.csv',
    }
    batch_calculate(model_dict, 'contrasive_analysis/results/full_dataset')

    model_dict_test_dataset = {k.replace('.csv', '_test_dataset.csv'): v for k, v in model_dict.items()}
    batch_calculate(model_dict_test_dataset, 'contrasive_analysis/results/test_dataset')

    # metrics = calcumate_metrics_per_class(r"D:\pythondata\results\RockPerceptron_TimeSeries\inference\Transformer_RockPerceptron_D512_L6.csv")
    # for key, metric in metrics.items():
    #     for item in ['ucs', 'kv']:
    #         metric[item][2] = pd.DataFrame(
    #             data=np.nan_to_num(metric[item][2].to_numpy() / np.nan_to_num(metric[item][2].to_numpy().sum(axis=1).reshape(-1, 1))),
    #             columns=metric[item][2].columns,
    #         )

    ii = 0