# >>> 成功加载本地数据
# 特征工程完成: 60 -> 73 维
#
# >>> [1/4] 执行训练集离群点清洗...
#     清洗掉 9 个异常样本。训练集剩余: 157
#
# >>> [2/4] 启动决策树网格搜索 (寻找最佳剪枝策略)...
# Fitting 5 folds for each of 540 candidates, totalling 2700 fits
# 最佳参数: {'dt__ccp_alpha': 0.0, 'dt__criterion': 'gini', 'dt__max_depth': 5, 'dt__min_samples_leaf': 1, 'dt__min_samples_split': 2}
# 最佳 CV F1: 0.8202
#
# >>> [3/4] 寻找最佳决策阈值...
# 校准后的最佳阈值: 0.9623
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

# 核心组件
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, ConfusionMatrixDisplay

plt.style.use('seaborn-v0_8-whitegrid')


# ==========================================
# 1. 自定义特征转换器
# ==========================================
class StatisticalFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    自动提取统计特征并支持在Pipeline中使用
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # 确保输入是DataFrame
        X = pd.DataFrame(X)

        X_stats = pd.DataFrame()
        # 全局统计量
        X_stats['mean'] = X.mean(axis=1)
        X_stats['std'] = X.std(axis=1)
        X_stats['skew'] = X.apply(skew, axis=1)
        X_stats['kurt'] = X.apply(kurtosis, axis=1)
        X_stats['energy'] = (X ** 2).sum(axis=1)

        # 局部频段特征 (模拟声纳的高低频段)
        # 将60个特征分为4个频段
        n_bands = 4
        band_size = X.shape[1] // n_bands
        for i in range(n_bands):
            start = i * band_size
            end = (i + 1) * band_size
            band_data = X.iloc[:, start:end]
            X_stats[f'band_{i}_mean'] = band_data.mean(axis=1)
            X_stats[f'band_{i}_std'] = band_data.std(axis=1)

        return pd.concat([X, X_stats], axis=1)


def load_data():
    try:
        df = pd.read_csv("sonar data.csv", header=None)
        print(">>> 成功加载本地数据")
    except FileNotFoundError:
        import requests, io
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
        s = requests.get(url).content
        df = pd.read_csv(io.StringIO(s.decode('utf-8')), header=None)
    return df


def run_optimized_decision_tree():
    # 1. 数据加载
    df = load_data()
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1].map({'M': 1, 'R': 0}).values  # 强制映射 M=1

    # 2. 预先进行特征工程
    extractor = StatisticalFeatureExtractor()
    X_enhanced = extractor.transform(X)

    # 【修复关键点】强制将所有列名转换为字符串
    X_enhanced.columns = X_enhanced.columns.astype(str)

    print(f"特征工程完成: {X.shape[1]} -> {X_enhanced.shape[1]} 维")

    # 3. 划分数据
    X_train, X_test, y_train, y_test = train_test_split(
        X_enhanced, y, test_size=0.2, random_state=42, stratify=y
    )

    # ==========================================
    # 4. 数据清洗 (Isolation Forest)
    # ==========================================
    print("\n>>> [1/4] 执行训练集离群点清洗...")
    iso = IsolationForest(contamination=0.05, random_state=42)
    # 现在列名统一为字符串，这里不会再报错了
    yhat = iso.fit_predict(X_train)
    mask = yhat != -1

    X_train_clean = X_train[mask]
    y_train_clean = y_train[mask]
    print(f"    清洗掉 {sum(~mask)} 个异常样本。训练集剩余: {len(X_train_clean)}")

    # ==========================================
    # 5. 构建 "旋转决策树" 管道 (Rotational Tree Strategy)
    # ==========================================
    pca_branch = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95))  # 保留95%方差的主成分
    ])

    union = FeatureUnion([
        ('raw', 'passthrough'),  # 保留原始+统计特征
        ('pca', pca_branch)  # 添加 PCA 特征
    ])

    pipeline = Pipeline([
        ('feats', union),
        ('dt', DecisionTreeClassifier(random_state=42))
    ])

    # ==========================================
    # 6. 核心：CCP剪枝与参数网格搜索
    # ==========================================
    param_grid = {
        'dt__criterion': ['gini', 'entropy'],
        'dt__max_depth': [None, 5, 7, 10, 15],
        'dt__min_samples_split': [2, 5, 10],
        'dt__min_samples_leaf': [1, 2, 4],
        'dt__ccp_alpha': [0.0, 0.005, 0.01, 0.015, 0.02, 0.03]
    }

    print("\n>>> [2/4] 启动决策树网格搜索 (寻找最佳剪枝策略)...")
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1)
    grid.fit(X_train_clean, y_train_clean)

    best_model = grid.best_estimator_
    print(f"最佳参数: {grid.best_params_}")
    print(f"最佳 CV F1: {grid.best_score_:.4f}")

    # ==========================================
    # 7. 独立阈值校准
    # ==========================================
    print("\n>>> [3/4] 寻找最佳决策阈值...")

    y_train_proba = cross_val_predict(best_model, X_train_clean, y_train_clean, cv=5, method='predict_proba')[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_train_clean, y_train_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx]

    print(f"校准后的最佳阈值: {best_thresh:.4f}")

    # ==========================================
    # 8. 最终评估与可视化
    # ==========================================
    print(f"\n>>> [4/4] 最终评估 (Threshold = {best_thresh:.4f})")

    y_test_proba = best_model.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= best_thresh).astype(int)

    acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)

    print("-" * 40)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("-" * 40)

    # --- 绘图区 ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. 阈值曲线
    axes[0].plot(thresholds, f1_scores[:-1], label='F1 Score', color='darkorange')
    axes[0].axvline(best_thresh, color='black', linestyle=':', label='Best T')
    axes[0].set_title("Threshold Tuning")
    axes[0].legend()

    # 2. 混淆矩阵
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Rock', 'Mine'])
    disp.plot(cmap='Greens', ax=axes[1], values_format='d', colorbar=False)
    axes[1].set_title(f"Confusion Matrix (F1={f1:.2f})")
    axes[1].grid(False)

    # 3. 树结构可视化 (只画前几层)
    # 获取PCA组件数量以生成正确的特征名列表
    pca_transformer = best_model.named_steps['feats'].transformer_list[1][1]['pca']
    # 如果已经fit过，可以直接拿n_components_
    n_pca = pca_transformer.n_components_

    feature_names = list(X_enhanced.columns) + [f"PCA_{i}" for i in range(n_pca)]

    tree_model = best_model.named_steps['dt']
    plot_tree(tree_model, max_depth=3, feature_names=feature_names,
              class_names=['Rock', 'Mine'], filled=True, ax=axes[2], fontsize=8)
    axes[2].set_title("Pruned Decision Tree (Top 3 Levels)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_optimized_decision_tree()