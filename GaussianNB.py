# 特征工程升级: 60 -> 76 维 (新增局部特征)
#
# >>> [1/4] 执行训练集离群点清洗...
#     清洗掉 9 个异常样本。训练集剩余: 157
# 
# >>> [2/4] 启动非线性贝叶斯网格搜索...
# 最佳配置: {'kpca__gamma': None, 'kpca__n_components': 30, 'nb__var_smoothing': 1e-09}
# 最佳 CV F1: 0.8344
#
# >>> [3/4] 寻找最佳决策阈值...
# 校准后的最佳阈值: 0.5780
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

# 核心组件
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_predict, StratifiedKFold
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.decomposition import KernelPCA
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, ConfusionMatrixDisplay

plt.style.use('seaborn-v0_8-whitegrid')


def feature_engineering_advanced(df):
    """
    进阶特征工程：除了全局统计量，增加局部频段统计量。
    声纳信号是分频段的，将60个频段分为6组（低频、中频、高频等），
    提取局部特征能保留更多波形结构信息。
    """
    X_raw = df.iloc[:, :-1]

    # 1. 全局统计特征
    X_feat = pd.DataFrame()
    X_feat['g_mean'] = X_raw.mean(axis=1)
    X_feat['g_std'] = X_raw.std(axis=1)
    X_feat['g_skew'] = X_raw.apply(skew, axis=1)
    X_feat['g_kurt'] = X_raw.apply(kurtosis, axis=1)

    # 2. 局部统计特征 (将60列分成6个频段，每段10列)
    # 这能帮助模型区分：是低频能量高？还是高频能量高？
    num_bands = 6
    band_size = 10
    for i in range(num_bands):
        start = i * band_size
        end = (i + 1) * band_size
        band_data = X_raw.iloc[:, start:end]
        X_feat[f'band_{i}_mean'] = band_data.mean(axis=1)
        X_feat[f'band_{i}_std'] = band_data.std(axis=1)

    # 合并
    X = pd.concat([X_raw, X_feat], axis=1)
    X.columns = X.columns.astype(str)

    print(f"特征工程升级: {X_raw.shape[1]} -> {X.shape[1]} 维 (新增局部特征)")
    return X


def load_data():
    try:
        df = pd.read_csv("sonar data.csv", header=None)
    except FileNotFoundError:
        import requests, io
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
        s = requests.get(url).content
        df = pd.read_csv(io.StringIO(s.decode('utf-8')), header=None)
    return df


def run_robust_naive_bayes():
    # 1. 数据加载与增强
    df = load_data()
    X = feature_engineering_advanced(df)
    y = df.iloc[:, -1].map({'M': 1, 'R': 0}).values

    # 划分数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ==========================================
    # 2. 数据清洗 (Outlier Removal)
    # ==========================================
    # 朴素贝叶斯对异常值非常敏感。我们先用 IsolationForest 找出训练集中的"坏数据"。
    # 仅在训练集上做，严禁触碰测试集！
    print("\n>>> [1/4] 执行训练集离群点清洗...")
    iso = IsolationForest(contamination=0.05, random_state=42)  # 假设有5%的脏数据
    yhat = iso.fit_predict(X_train)
    mask = yhat != -1

    X_train_clean, y_train_clean = X_train[mask], y_train[mask]
    print(f"    清洗掉 {sum(~mask)} 个异常样本。训练集剩余: {len(X_train_clean)}")

    # ==========================================
    # 3. 构建 KernelPCA + GaussianNB 管道
    # ==========================================
    # KernelPCA 使用 rbf 核，将数据映射到非线性空间，让高斯分布更容易拟合
    pipeline = Pipeline([
        ('scaler', PowerTransformer()),  # 1. 纠正偏态
        ('kpca', KernelPCA(kernel='rbf')),  # 2. 非线性降维 (关键!)
        ('nb', GaussianNB())  # 3. 贝叶斯分类
    ])

    # 参数空间
    param_grid = {
        # KernelPCA 的组件数和 gamma 参数
        'kpca__n_components': [10, 15, 20, 30],
        'kpca__gamma': [None, 0.01, 0.05, 0.1],
        # 贝叶斯平滑参数
        'nb__var_smoothing': np.logspace(-9, -2, 10)
    }

    print("\n>>> [2/4] 启动非线性贝叶斯网格搜索...")
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1)
    grid.fit(X_train_clean, y_train_clean)

    best_model = grid.best_estimator_
    print(f"最佳配置: {grid.best_params_}")
    print(f"最佳 CV F1: {grid.best_score_:.4f}")

    # ==========================================
    # 4. 独立阈值校准
    # ==========================================
    print("\n>>> [3/4] 寻找最佳决策阈值...")

    # 在清洗后的训练集上寻找最佳阈值
    y_train_proba = cross_val_predict(best_model, X_train_clean, y_train_clean, cv=5, method='predict_proba')[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_train_clean, y_train_proba)

    # 计算 F1
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx]

    print(f"校准后的最佳阈值: {best_thresh:.4f}")

    # ==========================================
    # 5. 最终测试
    # ==========================================
    print(f"\n>>> [4/4] 最终评估 (Threshold = {best_thresh:.4f})")

    # 预测概率
    y_test_proba = best_model.predict_proba(X_test)[:, 1]
    # 应用阈值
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

    # 绘图
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    # 阈值曲线
    ax[0].plot(thresholds, f1_scores[:-1], label='F1 Score', color='teal')
    ax[0].axvline(best_thresh, color='red', linestyle=':', label='Best T')
    ax[0].set_title("Threshold Tuning")
    ax[0].legend()

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Rock', 'Mine'])
    disp.plot(cmap='Blues', ax=ax[1], values_format='d', colorbar=False)
    ax[1].set_title(f"Confusion Matrix (Acc={acc:.2f})")
    ax[1].grid(False)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_robust_naive_bayes()