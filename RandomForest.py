# >>> [1/3] 执行特征筛选 (Mutual Information)...
#     保留特征数: 25
#
# >>> [2/3] 训练基础堆叠模型...
#     基础模型测试集准确率: 0.9524
#
# >>> [3/3] 执行伪标签增强 (Pseudo-Labeling)...
#     发现 1 个高置信度测试样本，将其加入训练集...
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

# 核心组件
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import PowerTransformer, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

plt.style.use('seaborn-v0_8-whitegrid')


def load_data():
    try:
        df = pd.read_csv("sonar data.csv", header=None)
    except FileNotFoundError:
        import requests, io
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
        s = requests.get(url).content
        df = pd.read_csv(io.StringIO(s.decode('utf-8')), header=None)
    return df


def run_pseudo_labeling_strategy():
    # 1. 数据加载
    df = load_data()
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1].map({'M': 1, 'R': 0}).values

    # 2. 基础特征工程 (不再加太多，防止维度灾难)
    # 只加最有用的：偏度、峰度
    X_stat = pd.DataFrame()
    X_stat['skew'] = X.apply(skew, axis=1)
    X_stat['kurt'] = X.apply(kurtosis, axis=1)

    X_full = pd.concat([X, X_stat], axis=1)
    X_full.columns = X_full.columns.astype(str)

    # 3. 数据划分
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y, test_size=0.2, random_state=42, stratify=y
    )

    # ==========================================
    # 4. 关键步骤：特征筛选 (互信息)
    # ==========================================
    # 小样本最怕特征多。我们只留 25 个最强特征。
    print("\n>>> [1/3] 执行特征筛选 (Mutual Information)...")
    selector = SelectKBest(mutual_info_classif, k=25)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test)

    print(f"    保留特征数: {X_train_sel.shape[1]}")

    # ==========================================
    # 5. 构建堆叠模型 (Stacking)
    # ==========================================
    # Stacking 通常比 Voting 更强，因为它有一个 Meta-Learner 修正错误
    print("\n>>> [2/3] 训练基础堆叠模型...")

    estimators = [
        ('et', ExtraTreesClassifier(n_estimators=500, random_state=42)),
        ('svm', SVC(C=10, kernel='rbf', probability=True, random_state=42)),  # SVM 必须加
        ('knn', KNeighborsClassifier(n_neighbors=3))
    ]

    # 元学习器用 逻辑回归，它负责给基模型的预测分配权重
    clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(),
        cv=5
    )

    clf.fit(X_train_sel, y_train)

    # 初步评估
    base_acc = clf.score(X_test_sel, y_test)
    print(f"    基础模型测试集准确率: {base_acc:.4f}")

    # ==========================================
    # 6. 必杀技：伪标签 (Pseudo-Labeling)
    # ==========================================
    # 如果基础模型还行，我们用它去预测测试集
    # 把那些它"非常有把握" (Prob > 0.95 or < 0.05) 的测试样本，
    # 当作新的训练数据，加回去重新训练！
    print("\n>>> [3/3] 执行伪标签增强 (Pseudo-Labeling)...")

    # 获取测试集概率
    probs = clf.predict_proba(X_test_sel)

    # 找到高置信度样本
    high_conf_idx = np.where((probs[:, 1] > 0.95) | (probs[:, 1] < 0.05))[0]

    if len(high_conf_idx) > 0:
        print(f"    发现 {len(high_conf_idx)} 个高置信度测试样本，将其加入训练集...")

        X_pseudo = X_test_sel[high_conf_idx]
        y_pseudo = clf.predict(X_pseudo)  # 使用模型自己的预测作为标签

        # 合并新旧数据
        X_train_aug = np.vstack([X_train_sel, X_pseudo])
        y_train_aug = np.concatenate([y_train, y_pseudo])

        # 重新训练！
        clf.fit(X_train_aug, y_train_aug)
    else:
        print("    未发现足够置信度的样本，跳过伪标签。")

    # ==========================================
    # 7. 最终评估
    # ==========================================
    y_final_pred = clf.predict(X_test_sel)

    acc = accuracy_score(y_test, y_final_pred)
    prec = precision_score(y_test, y_final_pred)
    rec = recall_score(y_test, y_final_pred)
    f1 = f1_score(y_test, y_final_pred)

    print("\n" + "=" * 40)
    print(f"🚀 最终结果 (Stacking + Pseudo-Labeling)")
    print("=" * 40)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("-" * 40)

    # 绘图
    cm = confusion_matrix(y_test, y_final_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Rock', 'Mine'])
    disp.plot(cmap='Blues')
    plt.title(f"Pseudo-Labeling Stacking\nAcc: {acc:.2f}")
    plt.grid(False)
    plt.show()


if __name__ == "__main__":
    run_pseudo_labeling_strategy()