from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb
from scipy.stats import randint, uniform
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


# 2. 为每个任务独立训练XGBoost模型
def train_xgboost_models(X_train, y_train):
    """
    为每个任务独立训练XGBoost分类器

    参数:
    X_train : 训练特征
    y_train : 训练标签，形状为(n_samples, 3)

    返回:
    models : 列表 - 包含三个训练好的XGBoost模型
    """
    models = []
    best_params = []

    # 为每个任务定义不同的超参数分布
    param_distributions = [
        # 围岩级别 (5个类别)
        {
            'n_estimators': randint(50, 300),
            'max_depth': randint(3, 10),
            'learning_rate': uniform(0.01, 0.3),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4),
            'gamma': uniform(0, 0.5),
            'reg_alpha': uniform(0, 1),
            'reg_lambda': uniform(0, 1)
        },
        # UCS (8个类别)
        {
            'n_estimators': randint(100, 500),
            'max_depth': randint(5, 15),
            'learning_rate': uniform(0.01, 0.2),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4),
            'gamma': uniform(0, 0.5),
            'reg_alpha': uniform(0, 1),
            'reg_lambda': uniform(0, 1)
        },
        # Kv (5个类别)
        {
            'n_estimators': randint(50, 300),
            'max_depth': randint(3, 10),
            'learning_rate': uniform(0.01, 0.3),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4),
            'gamma': uniform(0, 0.5),
            'reg_alpha': uniform(0, 1),
            'reg_lambda': uniform(0, 1)
        }
    ]

    for i, task in enumerate(TASK_NAMES):
        print(f"\n{'=' * 50}")
        print(f"训练 {task} XGBoost模型")
        print(f"{'=' * 50}")

        # 创建XGBoost分类器
        xgb_model = xgb.XGBClassifier(
            objective='multi:softmax',
            random_state=42,
            n_jobs=-1,  # 使用所有核心
            tree_method='hist'  # 更高效的内存使用
        )

        # 使用随机搜索进行超参数调优
        random_search = RandomizedSearchCV(
            xgb_model,
            param_distributions=param_distributions[i],
            n_iter=20,  # 尝试20组参数组合
            cv=3,
            scoring='accuracy',
            n_jobs=1,  # 设置为1避免并行问题
            verbose=1,
            random_state=42
        )

        print(f"开始随机搜索 {task} 的最佳超参数...")
        random_search.fit(X_train, y_train[:, i])

        print(f"最佳参数: {random_search.best_params_}")
        print(f"最佳交叉验证准确率: {random_search.best_score_:.4f}")

        # 保存最佳模型
        models.append(random_search.best_estimator_)
        best_params.append(random_search.best_params_)

    return models, best_params


# 6. 主函数
def main(dataset_info_path, test_volume=50, seed=33):
    model_name = 'xgboost'

    X_train, y_train, X_test, y_test = prepare_data(dataset_info_path, val_volume=20, test_volume=50, seed=33)

    print("\n开始训练XGBoost模型...")
    # 训练模型
    xgb_models, best_params = train_xgboost_models(X_train, y_train)

    print("\n开始评估模型...")
    # 评估模型
    results = evaluate_models(xgb_models, X_test, y_test)

    print("\n可视化结果...")
    # 可视化结果
    plot_confusion_accuracy(results, model_name)
    plot_feature_importance(xgb_models, model_name)

    print("\n保存模型...")
    # 保存模型
    save_models(xgb_models, best_params, f'{model_name}_tbm_models.joblib')

    print("\nXGBoost模型训练、评估和保存完成！")


if __name__ == "__main__":
    main(r"S:\Datasets\boring_record_annotated\dataset_info_handmade.json")