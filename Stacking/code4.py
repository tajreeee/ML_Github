import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier

from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# ============================================================
# LOAD DATA (COLAB PATH FIXED)
# ============================================================

df = pd.read_csv("/content/cardio_kaggle.csv", sep=";")

X = df.drop(columns=["cardio", "id"])
y = df["cardio"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# MODELS
# ============================================================

def get_model(name):
    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "DNN_MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300),
        "Logistic_Regression": LogisticRegression(max_iter=1000),
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "SVM": SVC(probability=True),
        "QDA": QuadraticDiscriminantAnalysis(),
        "GaussianProcess": GaussianNB(),
        "Gaussian_Process": GaussianNB(),
        "LightGBM": LGBMClassifier(verbose=-1),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=42),
        "CatBoost": CatBoostClassifier(verbose=0)
    }[name]


# ============================================================
# METRICS
# ============================================================

def get_metrics(y_true, y_pred):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred)
    }


# ============================================================
# EXPERIMENTS (UNCHANGED)
# ============================================================

experiments = [
    (["KNN","DNN_MLP","Logistic_Regression","LightGBM"], "RandomForest"),
    (["KNN","AdaBoost","LightGBM","RandomForest"], "SVM"),
    (["KNN","QDA","LightGBM","RandomForest"], "RandomForest"),
    (["KNN","LogisticRegression","QDA","LightGBM"], "RandomForest"),
    (["KNN","AdaBoost","LightGBM","GaussianProcess"], "SVM"),
    (["KNN","LightGBM","RandomForest","GaussianProcess"], "SVM"),
    (["KNN","DNN_MLP","SVM","CatBoost"], "RandomForest"),
    (["AdaBoost","QDA","GaussianProcess","CatBoost"], "SVM"),
    (["KNN","DNN_MLP","QDA","LightGBM"], "RandomForest"),
    (["KNN","DNN_MLP","LightGBM","GaussianProcess"], "RandomForest"),
    (["KNN","AdaBoost","GaussianProcess","CatBoost"], "RandomForest"),
    (["KNN","LightGBM","RandomForest","SVM"], "RandomForest"),
    (["KNN","QDA","RandomForest","SVM"], "RandomForest"),
    (["KNN","QDA","LightGBM","GaussianProcess"], "RandomForest"),
    (["LogisticRegression","QDA","LightGBM","RandomForest"], "SVM"),
    (["LogisticRegression","QDA","LightGBM","CatBoost"], "SVM"),
    (["QDA","LightGBM","RandomForest","GaussianProcess"], "RandomForest"),
    (["AdaBoost","LogisticRegression","QDA","LightGBM"], "SVM"),
    (["DNN_MLP","QDA","LightGBM","RandomForest"], "RandomForest"),
    (["AdaBoost","QDA","LightGBM","GaussianProcess"], "SVM"),
]


# ============================================================
# RUN
# ============================================================

results = []

for i, (base_names, meta_name) in enumerate(experiments):

    # ---------------- BASE MODELS ----------------
    base_models = [(n, get_model(n)) for n in base_names]

    for _, m in base_models:
        m.fit(X_train, y_train)

    # ---- BASE MODEL INDIVIDUAL METRICS (NOT AVERAGE) ----
    base_scores = []

    for name, model in base_models:
        preds = model.predict(X_test)
        metrics = get_metrics(y_test, preds)
        metrics["model"] = name
        base_scores.append(metrics)

    # Combine base models into one summary (AVERAGE)
    base_avg = {
        "acc": np.mean([m["acc"] for m in base_scores]),
        "precision": np.mean([m["precision"] for m in base_scores]),
        "recall": np.mean([m["recall"] for m in base_scores]),
        "f1": np.mean([m["f1"] for m in base_scores]),
    }

    # ---------------- META MODEL ----------------
    meta = get_model(meta_name)

    stack = StackingClassifier(
        estimators=base_models,
        final_estimator=meta,
        passthrough=False
    )

    stack.fit(X_train, y_train)
    meta_preds = stack.predict(X_test)

    meta_metrics = get_metrics(y_test, meta_preds)

    # ---------------- STORE ----------------
    results.append({
        "Model_Set": i + 1,
        "Base_Models": base_names,
        "Meta_Model": meta_name,

        # BASE (FULL)
        "Base_Accuracy": base_avg["acc"],
        "Base_Precision": base_avg["precision"],
        "Base_Recall": base_avg["recall"],
        "Base_F1": base_avg["f1"],

        # META (FULL)
        "Meta_Accuracy": meta_metrics["acc"],
        "Meta_Precision": meta_metrics["precision"],
        "Meta_Recall": meta_metrics["recall"],
        "Meta_F1": meta_metrics["f1"],
    })

    print(f"\n================ EXPERIMENT {i+1} ================")
    print("Base Models:", base_names)
    print("Meta Model:", meta_name)
    print("BASE:", base_avg)
    print("META:", meta_metrics)


# ============================================================
# FINAL TABLE
# ============================================================

results_df = pd.DataFrame(results)

print("\n\n================ FINAL RESULTS ================")
print(results_df)