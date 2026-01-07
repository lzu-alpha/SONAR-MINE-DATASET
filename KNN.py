# >>> [1/3] 网格搜索最佳参数 (Grid Search)...
# 最佳参数: {'knn__metric': 'euclidean', 'knn__n_neighbors': 5, 'knn__weights': 'distance', 'nca__n_components': 15}
# 最佳 CV F1: 0.8586
#
# >>> [2/3] 执行独立阈值校准...
# 校准后的最佳阈值: 0.5599 (默认是 0.5)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, ConfusionMatrixDisplay

plt.style.use('seaborn-v0_8-whitegrid')


def run_final_solution():
    # ==========================================
    # 1. 数据准备 (强制 M=1, R=0)
    # ==========================================
    try:
        df = pd.read_csv("sonar data.csv", header=None)
    except FileNotFoundError:
        # 在线备用加载
        import requests, io
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
        s = requests.get(url).content
        df = pd.read_csv(io.StringIO(s.decode('utf-8')), header=None)

    X = df.iloc[:, :-1]
    y_str = df.iloc[:, -1]

    # 【核心修正】强制映射：M(水雷)=1, R(岩石)=0
    # 这样 Positive Class 就是 1，所有的指标计算都会恢复正常
    y = y_str.map({'M': 1, 'R': 0}).values

    print(f">>> 数据加载完成。正样本(M)数量: {sum(y)} / {len(y)}")

    # 划分数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ==========================================
    # 2. 构建 NCA + k-NN 管道
    # ==========================================
    # NCA (Neighborhood Components Analysis) 是目前处理 k-NN 高维数据的 SOTA 方法之一
    pipe = Pipeline([
        ('scaler', PowerTransformer()),  # 纠正偏态
        ('nca', NeighborhoodComponentsAnalysis(random_state=42)),  # 降维与度量学习
        ('knn', KNeighborsClassifier())
    ])

    # 参数空间
    param_grid = {
        'nca__n_components': [15, 20, 30, 40],  # 降维后的特征数
        'knn__n_neighbors': [3, 5, 7, 9],  # k值
        'knn__weights': ['distance'],  # 距离加权通常更好
        'knn__metric': ['manhattan', 'euclidean']
    }

    print("\n>>> [1/3] 网格搜索最佳参数 (Grid Search)...")
    grid = GridSearchCV(pipe, param_grid, cv=5, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    print(f"最佳参数: {grid.best_params_}")
    print(f"最佳 CV F1: {grid.best_score_:.4f}")

    # ==========================================
    # 3. 独立阈值校准 (Threshold Calibration)
    # ==========================================
    print("\n>>> [2/3] 执行独立阈值校准...")

    # 使用交叉验证获取训练集的“干净”概率预测
    # 注意：method='predict_proba' 返回 [Class0_Prob, Class1_Prob]
    # 我们只取 Class 1 (Index 1) 的概率
    y_train_proba = cross_val_predict(best_model, X_train, y_train, cv=5, method='predict_proba')[:, 1]

    # 计算不同阈值下的 Precision/Recall/F1
    precisions, recalls, thresholds = precision_recall_curve(y_train, y_train_proba)

    # 计算 F1 Score
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    # 找到最佳 F1 对应的阈值
    best_idx = np.argmax(f1_scores)
    # thresholds 数组比 precision/recall 数组短 1，所以要注意索引
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    print(f"校准后的最佳阈值: {best_thresh:.4f} (默认是 0.5)")

    # 绘制阈值曲线
    plt.figure(figsize=(10, 4))
    plt.plot(thresholds, f1_scores[:-1], label='F1 Score', color='red', linewidth=2)
    plt.plot(thresholds, precisions[:-1], label='Precision', linestyle='--')
    plt.plot(thresholds, recalls[:-1], label='Recall', linestyle='--')
    plt.axvline(best_thresh, color='black', linestyle=':', label=f'Best T={best_thresh:.2f}')
    plt.title("Threshold Calibration Curve (Training Data)")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.legend()
    plt.show()

    # ==========================================
    # 4. 最终测试 (应用最佳阈值)
    # ==========================================
    print(f"\n>>> [3/3] 最终测试集评估 (Threshold = {best_thresh:.4f})")

    # 获取测试集概率
    y_test_proba = best_model.predict_proba(X_test)[:, 1]

    # 应用自定义阈值
    y_test_pred = (y_test_proba >= best_thresh).astype(int)

    # 指标计算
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

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_test_pred)
    labels = ['Rock (0)', 'Mine (1)']

    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap='Blues', values_format='d')
    plt.title(f"Final Result (T={best_thresh:.2f})\nAcc: {acc:.2f}, F1: {f1:.2f}")
    plt.grid(False)
    plt.show()


if __name__ == "__main__":
    run_final_solution()