# 最佳参数: {'mlp__activation': 'relu', 'mlp__alpha': 0.1, 'mlp__hidden_layer_sizes': (100,), 'mlp__max_iter': 2000, 'mlp__solver': 'lbfgs'}
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import PowerTransformer, PolynomialFeatures
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

plt.style.use('seaborn-v0_8-whitegrid')


def feature_engineering(df):
    X_raw = df.iloc[:, :-1]

    # 仅保留最强的统计特征，防止维度爆炸
    X_feat = pd.DataFrame()
    X_feat['std'] = X_raw.std(axis=1)
    X_feat['skew'] = X_raw.apply(skew, axis=1)
    # 能量
    X_feat['energy'] = (X_raw ** 2).sum(axis=1)

    X = pd.concat([X_raw, X_feat], axis=1)
    X.columns = X.columns.astype(str)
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


def run_wide_mlp():
    # 1. 数据准备
    df = load_data()
    X = feature_engineering(df)
    y = df.iloc[:, -1].map({'M': 1, 'R': 0}).values

    # 划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ==========================================
    # 2. 构建 "宽体" MLP 管道
    # ==========================================
    # 策略：升维 -> 筛选 -> 浅层宽网络
    pipeline = Pipeline([
        ('scaler', PowerTransformer()),  # 1. 正态化
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),  # 2. 升维 (特征交互)
        ('selector', SelectKBest(f_classif, k=100)),  # 3. 筛选前100个最强交互特征
        ('mlp', MLPClassifier(random_state=42))
    ])

    # ==========================================
    # 3. 网格搜索
    # ==========================================
    param_grid = {
        # 宽网络：隐藏层节点多于输入层
        'mlp__hidden_layer_sizes': [(100,), (200,)],
        'mlp__activation': ['tanh', 'relu'],  # Tanh 对交互特征往往表现不错
        'mlp__solver': ['adam', 'lbfgs'],  # lbfgs 是小样本的神器 (比Adam收敛更快更准)
        'mlp__alpha': [0.1, 1.0, 5.0],  # 强正则化，防止过拟合
        'mlp__max_iter': [2000]
    }

    print("\n>>> [1/2] 启动宽体 MLP 网格搜索...")
    # 使用 lbfgs 时不支持 early_stopping，所以要注意 alpha 的调节
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    print(f"最佳参数: {grid.best_params_}")
    print(f"最佳 CV Accuracy: {grid.best_score_:.4f}")

    # ==========================================
    # 4. 最终评估
    # ==========================================
    print("\n>>> [2/2] 最终测试集评估...")
    y_pred = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("-" * 40)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("-" * 40)

    # 绘图
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Rock', 'Mine'])
    disp.plot(cmap='Oranges')
    plt.title(f"Wide MLP (PolyFeatures)\nAcc: {acc:.2f}")
    plt.grid(False)
    plt.show()


if __name__ == "__main__":
    run_wide_mlp()