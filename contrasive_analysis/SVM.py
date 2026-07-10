from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from contrasive_analysis.utils import (
    prepare_data,
    evaluate_models,
    plot_confusion_accuracy,
    plot_feature_coef,
    plot_feature_importance,
    save_models,
    load_models,
    TASK_NAMES,
)


# 2. SVM模型训练函数（独立任务）
def train_svm_models(X_train, y_train):
    """
    为每个任务独立训练SVM分类器

    参数:
    X_train : 训练特征
    y_train : 训练标签，形状为(n_samples, 3)

    返回:
    models : 列表 - 包含三个训练好的SVM模型
    """
    models = []
    best_params = []

    # 为每个任务定义不同的超参数网格
    param_grids = [
        # 围岩级别 (5个类别)
        {'C': [0.1, 1, 10], 'gamma': [0.01, 0.1, 1]},
        # UCS (8个类别)
        {'C': [1, 10, 100], 'gamma': [0.001, 0.01, 0.1]},
        # Kv (5个类别)
        {'C': [0.1, 1, 10], 'gamma': [0.01, 0.1, 1]}
    ]

    for i, task in enumerate(TASK_NAMES):
        print(f"\n{'=' * 50}")
        print(f"训练 {task} 分类模型")
        print(f"{'=' * 50}")

        # 创建SVM分类器
        svm = SVC(kernel='rbf', probability=True, class_weight='balanced')

        # 使用网格搜索进行超参数调优
        grid_search = GridSearchCV(
            svm,
            param_grids[i],
            cv=3,
            scoring='accuracy',
            n_jobs=1,  # 限制并行作业数
            verbose=1
        )

        # 训练当前任务的模型
        grid_search.fit(X_train, y_train[:, i])

        print(f"最佳参数: {grid_search.best_params_}")
        print(f"最佳交叉验证准确率: {grid_search.best_score_:.4f}")

        # 保存最佳模型
        models.append(grid_search.best_estimator_)
        best_params.append(grid_search.best_params_)

    return models, best_params


# 7. 主函数
def main(dataset_info_path, test_volume=50, seed=33):
    model_name = 'svm'

    X_train, y_train, X_test, y_test = prepare_data(dataset_info_path, val_volume=20, test_volume=50, seed=33)

    print("\n开始训练模型...")
    # 训练模型
    svm_models, best_params = train_svm_models(X_train, y_train)

    print("\n开始评估模型...")
    # 评估模型
    results = evaluate_models(svm_models, X_test, y_test)

    print("\n可视化结果...")
    # 可视化结果
    plot_confusion_accuracy(results, model_name)

    print("\n保存模型...")
    # 保存模型
    save_models(svm_models, best_params, f'{model_name}_tbm_models.joblib')

    print("SVM模型训练、评估和保存完成！")


if __name__ == "__main__":
    main(r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json")