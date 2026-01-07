# 特征工程完成，当前维度: 72
# 校准后的最佳阈值: 0.5774
# 该模型使用了 Nystroem 方法将数据映射到了 200 维的非线性空间。
# 使用了 ElasticNet (l1_ratio=0.5) 来处理特征相关性。
# 通过 Bagging 集成了 50 个这样的逻辑回归模型，显著降低了方差。
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

# 核心组件
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_predict, StratifiedKFold
from sklearn.preprocessing import PowerTransformer, StandardScaler, PolynomialFeatures
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import BaggingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, ConfusionMatrixDisplay

plt.style.use('seaborn-v0_8-whitegrid')


# ==========================================
# 1. 高级特征工程 (统计 + 差分)
# ==========================================
def feature_engineering(df):
    X_raw = df.iloc[:, :-1]

    X_feat = pd.DataFrame()
    # 基础统计
    X_feat['mean'] = X_raw.mean(axis=1)
    X_feat['std'] = X_raw.std(axis=1)
    X_feat['skew'] = X_raw.apply(skew, axis=1)
    X_feat['kurt'] = X_raw.apply(kurtosis, axis=1)

    # 能量与熵 (Energy & Entropy)
    # 能量：信号幅度的平方和
    X_feat['energy'] = (X_raw ** 2).sum(axis=1)
    # 差分绝对值之和 (TV - Total Variation)：衡量信号的"抖动"程度
    X_feat['tv'] = X_raw.diff(axis=1).abs().sum(axis=1)

    # 局部频段特征 (3个频段：低、中、高)
    n_bands = 3
    band_size = X_raw.shape[1] // n_bands
    for i in range(n_bands):
        band = X_raw.iloc[:, i * band_size: (i + 1) * band_size]
        X_feat[f'band_{i}_mean'] = band.mean(axis=1)
        X_feat[f'band_{i}_std'] = band.std(axis=1)

    X = pd.concat([X_raw, X_feat], axis=1)
    X.columns = X.columns.astype(str)
    return X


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


def run_kernel_logistic_regression():
    # 1. 数据准备
    df = load_data()
    X = feature_engineering(df)
    y = df.iloc[:, -1].map({'M': 1, 'R': 0}).values

    print(f"特征工程完成，当前维度: {X.shape[1]}")

    # 划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ==========================================
    # 2. 构建 "核化逻辑回归" (Kernelized LR)
    # ==========================================
    # 逻辑：
    # 1. PowerTransformer: 让数据服从正态分布 (LR的前提)
    # 2. Nystroem: 特征映射，模拟 RBF 核，将数据升维到非线性空间
    # 3. LogisticRegression: 使用 ElasticNet (L1+L2) 处理高维稀疏性

    base_lr = LogisticRegression(
        solver='saga',  # SAGA 求解器支持 ElasticNet
        penalty='elasticnet',
        class_weight='balanced',
        max_iter=10000,  # 保证收敛
        random_state=42
    )

    pipeline = Pipeline([
        ('scaler', PowerTransformer()),
        ('kernel', Nystroem(kernel='rbf', random_state=42)),  # 核心组件
        ('lr', base_lr)
    ])

    # ==========================================
    # 3. 网格搜索 (Grid Search)
    # ==========================================
    param_grid = {
        # 核映射的维度：越高拟合越强，但也越慢
        'kernel__n_components': [50, 100, 200],
        # 核函数的 gamma
        'kernel__gamma': [None, 0.01, 0.1, 1.0],
        # 逻辑回归的正则化强度 (C越小正则越强)
        'lr__C': [0.1, 1, 10, 100],
        # L1 vs L2 的比例 (1=Lasso, 0=Ridge)
        'lr__l1_ratio': [0.1, 0.5, 0.9]
    }

    print("\n>>> [1/4] 启动逻辑回归网格搜索 (寻找最佳超平面)...")
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    best_pipe = grid.best_estimator_
    print(f"最佳 F1: {grid.best_score_:.4f}")
    print(f"最佳参数: {grid.best_params_}")

    # ==========================================
    # 4. 进阶：Bagging 增强 (Bagging LR)
    # ==========================================
    # 单个 LR 可能对方差敏感，我们用 Bagging 把它包起来
    # 直接使用刚才找到的最佳参数来构建 Bagging
    print("\n>>> [2/4] 构建 Bagging 集成逻辑回归...")

    bagging_lr = BaggingClassifier(
        estimator=best_pipe,
        n_estimators=50,  # 50 个 LR 投票
        max_samples=0.8,  # 每次只看 80% 的数据
        max_features=1.0,
        bootstrap=True,
        n_jobs=-1,
        random_state=42
    )

    bagging_lr.fit(X_train, y_train)

    # ==========================================
    # 5. 独立阈值校准
    # ==========================================
    print("\n>>> [3/4] 寻找最佳决策阈值...")
    # 获取 Bagging 后的平均概率
    y_train_proba = cross_val_predict(bagging_lr, X_train, y_train, cv=5, method='predict_proba')[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_train, y_train_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx]
    print(f"校准后的最佳阈值: {best_thresh:.4f}")

    # ==========================================
    # 6. 最终评估
    # ==========================================
    print(f"\n>>> [4/4] 最终测试集评估 (Threshold = {best_thresh:.4f})")

    y_test_proba = bagging_lr.predict_proba(X_test)[:, 1]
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

    # 1. 阈值调优图
    ax[0].plot(thresholds, f1_scores[:-1], label='F1 Score', color='navy')
    ax[0].axvline(best_thresh, linestyle=':', color='red', label='Best Threshold')
    ax[0].set_title("LR Threshold Tuning")
    ax[0].set_xlabel("Probability Threshold")
    ax[0].set_ylabel("F1 Score")
    ax[0].legend()

    # 2. 混淆矩阵
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Rock', 'Mine'])
    disp.plot(cmap='Blues', ax=ax[1], values_format='d', colorbar=False)
    ax[1].set_title(f"Bagged Kernel LR\nAcc: {acc:.2f}")
    ax[1].grid(False)

    plt.tight_layout()
    plt.show()

    # 3. 打印模型系数解读 (由于使用了Kernel，不能直接打印系数，但可以解释)
    print("\n[模型原理解析]")
    print(f"该模型使用了 Nystroem 方法将数据映射到了 {grid.best_params_['kernel__n_components']} 维的非线性空间。")
    print(f"使用了 ElasticNet (l1_ratio={grid.best_params_['lr__l1_ratio']}) 来处理特征相关性。")
    print(f"通过 Bagging 集成了 50 个这样的逻辑回归模型，显著降低了方差。")


if __name__ == "__main__":
    run_kernel_logistic_regression()