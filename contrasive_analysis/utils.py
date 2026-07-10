import os
import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import loguniform
from data import HandmadeFeatureDataset


TASK_NAMES = ['Grade', 'UCS', 'Kv']


def prepare_data(dataset_info_path, val_volume=20, test_volume=50, seed=33):
    """
    准备数据集
    """
    # 设置文件路径
    dataset_info_path = Path(dataset_info_path)
    data_root = dataset_info_path.parent

    with open(dataset_info_path, 'r', encoding='utf-8') as f:
        dataset_info = json.load(f)

    X_test = y_test = None

    full_dataset = HandmadeFeatureDataset(dataset_info, data_root)
    test_dataset = None

    if val_volume == 0 and test_volume == 0:
        train_dataset = full_dataset
    elif val_volume > 0 and test_volume == 0:
        train_dataset, test_dataset = full_dataset.split(val_volume=val_volume, seed=seed)
    elif val_volume == 0 and test_volume > 0:
        train_dataset, test_dataset = full_dataset.split(val_volume=test_volume, seed=seed)
    else:
        train_dataset, val_dataset, test_dataset = full_dataset.split(val_volume=val_volume, test_volume=test_volume, seed=seed)

    if test_dataset is not None:
        # 准备测试数据
        X_test = []
        y_test = []

        for features, labels, _ in\
                test_dataset:
            X_test.append(features)
            y_test.append(labels)

        X_test = np.vstack(X_test)
        y_test = np.vstack(y_test)
    else:
        train_dataset = full_dataset

    # 准备训练数据
    X_train = []
    y_train = []

    for features, labels, _ in train_dataset:
        X_train.append(features)
        y_train.append(labels)

    X_train = np.vstack(X_train)
    y_train = np.vstack(y_train)

    return X_train, y_train, X_test, y_test


# 3. 模型评估函数
def evaluate_models(models, X_test, y_test):
    """
    评估模型性能

    参数:
    models : 列表 - 训练好的模型
    X_test : 测试特征
    y_test : 测试标签

    返回:
    results : dict - 包含各任务评估指标的字典
    """
    results = {}

    for i, model in enumerate(models):
        task = TASK_NAMES[i]
        y_true = y_test[:, i]
        y_pred = model.predict(X_test)

        # 计算准确率
        acc = accuracy_score(y_true, y_pred)

        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)

        # 分类报告
        report = classification_report(
            y_true,
            y_pred,
            output_dict=True
        )

        results[task] = {
            'accuracy': acc,
            'confusion_matrix': cm,
            'classification_report': report
        }

        print(f"\n{'=' * 50}")
        print(f"{task} 评估结果")
        print(f"{'=' * 50}")
        print(f"准确率: {acc:.4f}")
        print("分类报告:")
        print(classification_report(y_true, y_pred))
        print(f"混淆矩阵:\n{cm}")

    return results


# 4. 可视化结果函数
def plot_confusion_accuracy(results, model_name):
    """
    可视化评估结果

    参数:
    models : 列表 - 训练好的模型
    results : dict - 评估结果字典
    model_name : str - 模型名称（用于保存文件）
    """
    # 创建图表
    fig, axes = plt.subplots(1, len(TASK_NAMES), figsize=(18, 5))

    if len(TASK_NAMES) == 1:
        axes = [axes]

    # 绘制每个任务的混淆矩阵
    for i, task in enumerate(TASK_NAMES):
        cm = results[task]['confusion_matrix']
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            ax=axes[i]
        )
        axes[i].set_title(f'{task} 混淆矩阵')
        axes[i].set_xlabel('预测标签')
        axes[i].set_ylabel('真实标签')

    plt.tight_layout()
    plt.savefig(f'{model_name}_confusion_matrices.png', dpi=300)
    plt.show()

    # 绘制准确率比较图
    accuracies = [results[task]['accuracy'] for task in TASK_NAMES]

    plt.figure(figsize=(10, 6))
    plt.bar(TASK_NAMES, accuracies, color=['skyblue', 'lightgreen', 'salmon'])
    plt.title(f'{model_name}各任务分类准确率比较')
    plt.ylabel('准确率')
    plt.ylim(0, 1)

    # 在柱子上方添加准确率数值
    for i, acc in enumerate(accuracies):
        plt.text(i, acc + 0.02, f'{acc:.4f}', ha='center')

    plt.savefig(f'{model_name}_accuracy_comparison.png', dpi=300)
    plt.show()


def plot_feature_coef(models, model_name):
    # 为每个任务绘制特征系数图
    feature_names = [
        # 刀盘转速特征
        'RS-mean', 'RS-std', 'RS-autocorr-lag1', 'RS-autocorr-lag2', 'RS-autocorr-lag3', 'RS-autocorr-lag4',
        'RS-diff-mean', 'RS-diff-std', 'RS-FFT-PeakFreq', 'RS-FFT-PeakMag',
        # 刀盘扭矩特征
        'Tor-mean', 'Tor-std', 'Tor-autocorr-lag1', 'Tor-autocorr-lag2', 'Tor-autocorr-lag3', 'Tor-autocorr-lag4',
        'Tor-diff-mean', 'Tor-diff-std', 'Tor-FFT-PeakFreq', 'Tor-FFT-PeakMag',
        # 总推力特征
        'Th-mean', 'Th-std', 'Th-autocorr-lag1', 'Th-autocorr-lag2', 'Th-autocorr-lag3', 'Th-autocorr-lag4',
        'Th-diff-mean', 'Th-diff-std', 'Th-FFT-PeakFreq', 'Th-FFT-PeakMag',
        # 贯入度特征
        'PR-mean', 'PR-std', 'PR-autocorr-lag1', 'PR-autocorr-lag2', 'PR-autocorr-lag3', 'PR-autocorr-lag4',
        'PR-diff-mean', 'PR-diff-std', 'PR-FFT-PeakFreq', 'PR-FFT-PeakMag',
        # 序列间相关系数
        'RS-Tor', 'RS-Th', 'RS-PR', 'Tor-Th', 'Tor-PR', 'Th-PR'
    ]

    for i, task in enumerate(TASK_NAMES):
        plt.figure(figsize=(15, 10))

        # 获取当前任务的逻辑回归系数
        if hasattr(models[i], 'coef_'):
            # 对于多分类，coef_形状为(n_classes, n_features)
            coefficients = models[i].coef_
            n_classes = coefficients.shape[0]

            # 为每个类别绘制系数图
            for class_idx in range(n_classes):
                plt.subplot(n_classes, 1, class_idx + 1)

                # 获取当前类别的系数
                coef = coefficients[class_idx]

                # 排序系数
                indices = np.argsort(np.abs(coef))[::-1]
                sorted_features = [feature_names[j] for j in indices]
                sorted_coef = coef[indices]

                # 绘制前20个系数的绝对值
                n_features = min(20, len(coef))
                colors = ['red' if x < 0 else 'blue' for x in sorted_coef[:n_features]]
                plt.barh(range(n_features), np.abs(sorted_coef[:n_features])[::-1],
                         align='center', color=colors[::-1])
                plt.yticks(range(n_features), sorted_features[:n_features][::-1])
                plt.xlabel('特征系数绝对值')
                plt.title(f'类别 {class_idx + 1} 特征系数 (正:蓝, 负:红)')

            plt.tight_layout()
            plt.suptitle(f'{model_name}特征系数 ({task}分类)', y=1.02)
            plt.savefig(f'{model_name}_{task}_feature_coefficients.png', dpi=300, bbox_inches='tight')
            plt.show()
        else:
            print(f"模型 {task} 没有系数属性")

def plot_feature_importance(models, model_name):
    """
    可视化评估结果

    参数:
    models : 列表 - 训练好的模型
    results : dict - 评估结果字典
    model_name : str - 模型名称（用于保存文件）
    """

    # 为每个任务绘制特征重要性图
    feature_names = [
        # 刀盘转速特征
        'RS-mean', 'RS-std', 'RS-autocorr-lag1', 'RS-autocorr-lag2', 'RS-autocorr-lag3', 'RS-autocorr-lag4',
        'RS-diff-mean', 'RS-diff-std', 'RS-FFT-PeakFreq', 'RS-FFT-PeakMag',
        # 刀盘扭矩特征
        'Tor-mean', 'Tor-std', 'Tor-autocorr-lag1', 'Tor-autocorr-lag2', 'Tor-autocorr-lag3', 'Tor-autocorr-lag4',
        'Tor-diff-mean', 'Tor-diff-std', 'Tor-FFT-PeakFreq', 'Tor-FFT-PeakMag',
        # 总推力特征
        'Th-mean', 'Th-std', 'Th-autocorr-lag1', 'Th-autocorr-lag2', 'Th-autocorr-lag3', 'Th-autocorr-lag4',
        'Th-diff-mean', 'Th-diff-std', 'Th-FFT-PeakFreq', 'Th-FFT-PeakMag',
        # 贯入度特征
        'PR-mean', 'PR-std', 'PR-autocorr-lag1', 'PR-autocorr-lag2', 'PR-autocorr-lag3', 'PR-autocorr-lag4',
        'PR-diff-mean', 'PR-diff-std', 'PR-FFT-PeakFreq', 'PR-FFT-PeakMag',
        # 序列间相关系数
        'RS-Tor', 'RS-Th', 'RS-PR', 'Tor-Th', 'Tor-PR', 'Th-PR'
    ]

    for i, task in enumerate(TASK_NAMES):
        plt.figure(figsize=(12, 8))

        # 获取当前任务的XGBoost特征重要性
        feature_importances = models[i].feature_importances_

        # 排序特征重要性
        indices = np.argsort(feature_importances)[::-1]
        sorted_features = [feature_names[j] for j in indices]
        sorted_importances = feature_importances[indices]

        # 绘制前20个重要特征
        n_features = min(20, len(feature_importances))
        plt.barh(range(n_features), sorted_importances[:n_features][::-1], align='center')
        plt.yticks(range(n_features), sorted_features[:n_features][::-1])
        plt.xlabel('Feature Importance (Gain)')
        plt.title(f'{model_name} Feature Importance ({task})')
        plt.tight_layout()
        plt.savefig(f'{model_name}_{task}_feature_importance.png', dpi=300)
        plt.show()


# 5. 模型保存与加载函数
def save_models(models, best_params, filename):
    """保存模型和缩放器"""
    model_data = {
        'models': models,
        'best_params': best_params,
    }
    joblib.dump(model_data, filename)
    print(f"模型已保存至 {filename}")


def load_models(filename):
    """加载模型和缩放器"""
    model_data = joblib.load(filename)
    return model_data['models'], model_data['best_params']


def export_proba_predictions(dataset_info_path, model_filename, output_path, val_volume=0, test_volume=0, seed=None):
    # 设置文件路径
    dataset_info_path = Path(dataset_info_path)
    data_root = dataset_info_path.parent

    with open(dataset_info_path, 'r', encoding='utf-8') as f:
        dataset_info = json.load(f)

    dataset = HandmadeFeatureDataset(dataset_info, data_root)
    if val_volume == 0 and test_volume == 0:
        pass
    elif val_volume > 0 and test_volume == 0:
        _, dataset = dataset.split(val_volume=val_volume, seed=seed)
    elif val_volume == 0 and test_volume > 0:
        _, dataset = dataset.split(val_volume=test_volume, seed=seed)
    else:
        _, __, dataset = dataset.split(val_volume=val_volume, test_volume=test_volume, seed=seed)

    # 准备数据
    X = []
    y = []
    entries = []

    for features, labels, entry in dataset:
        X.append(features)
        y.append(labels)
        entries.append(entry)

    X = np.vstack(X)
    y = np.vstack(y)

    models, _ = load_models(model_filename)

    grade_prob = models[0].predict_proba(X)
    ucs_prob = models[1].predict_proba(X)
    kv_prob = models[2].predict_proba(X)

    grade_prob = np.hstack([grade_prob, np.zeros(grade_prob.shape[0]).reshape(-1, 1)])

    df_data = np.hstack([
        np.array([entry['name'] for entry in entries]).reshape(-1, 1),
        grade_prob,
        y[:, 0].reshape(-1, 1),
        ucs_prob,
        y[:, 1].reshape(-1, 1),
        kv_prob,
        y[:, 2].reshape(-1, 1)
    ])

    df = pd.DataFrame(
        columns=(
                ['name', ]
                + [f'Grade_{i}' for i in range(5)]
                + ['Grade_Label',]
                + [f'UCS_{i}' for i in range(8)]
                + ['UCS_Label',]
                + [f'KV_{i}' for i in range(5)]
                + ['KV_Label',]
        ),
        data = df_data
    )

    df.to_csv(output_path, index=False)


if __name__ == '__main__':
    # export_proba_predictions(
    #     r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json",
    #     'svm_tbm_models.joblib',
    #     'svm_tbm_predictions.csv'
    # )
    # export_proba_predictions(
    #     r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json",
    #     'random_forest_tbm_models.joblib',
    #     'random_forest_tbm_predictions.csv'
    # )
    # export_proba_predictions(
    #     r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json",
    #     'xgboost_tbm_models.joblib',
    #     'xgboost_tbm_predictions.csv'
    # )
    # export_proba_predictions(
    #     r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json",
    #     'logistic_regression_tbm_models.joblib',
    #     'logistic_regression_tbm_predictions.csv'
    # )

    export_proba_predictions(
        r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json",
        'svm_tbm_models.joblib',
        'svm_tbm_predictions_test_dataset.csv',
        val_volume=20,
        test_volume=50,
        seed=33
    )
    export_proba_predictions(
        r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json",
        'random_forest_tbm_models.joblib',
        'random_forest_tbm_predictions_test_dataset.csv',
        val_volume=20,
        test_volume=50,
        seed=33
    )
    export_proba_predictions(
        r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json",
        'xgboost_tbm_models.joblib',
        'xgboost_tbm_predictions_test_dataset.csv',
        val_volume=20,
        test_volume=50,
        seed=33
    )
    export_proba_predictions(
        r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json",
        'logistic_regression_tbm_models.joblib',
        'logistic_regression_tbm_predictions_test_dataset.csv',
        val_volume=20,
        test_volume=50,
        seed=33
    )



