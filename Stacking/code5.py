# ============================================================
# INSTALL (RUN IN COLAB FIRST)
# ============================================================

!pip install lightgbm
!pip install catboost
!pip install xgboost

# ============================================================
# IMPORTS
# ============================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from itertools import combinations

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# MODELS
# ============================================================

from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    StackingClassifier
)

from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
    SGDClassifier
)

from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessClassifier

from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

import joblib

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv('/content/cleveland.csv')

target_column = 'target'

X = df.drop(columns=[target_column])
y = df[target_column]

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# ============================================================
# BASE MODELS
# ============================================================

models = {

    'KNN': KNeighborsClassifier(),

    'MLP': MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=1000,
        random_state=42
    ),

    'AdaBoost': AdaBoostClassifier(
        n_estimators=100,
        random_state=42
    ),

    'LogReg': LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    'QDA': QuadraticDiscriminantAnalysis(),

    'LightGBM': LGBMClassifier(
        n_estimators=100,
        random_state=42
    ),

    'XGBoost': XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    ),

    'RandomForest': RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    'SVM': SVC(
        probability=True,
        random_state=42
    ),

    'GaussianProcess': GaussianProcessClassifier(),

    'CatBoost': CatBoostClassifier(
        iterations=100,
        verbose=0,
        random_state=42
    ),

    'Ridge': RidgeClassifier(),

    'Lasso': SGDClassifier(
        loss='log_loss',
        penalty='l1',
        max_iter=1000,
        random_state=42
    )
}

# ============================================================
# META MODELS
# ============================================================

meta_learners = {

    'Logistic_Meta': LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    'RandomForest_Meta': RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    'SVM_Meta': SVC(
        probability=True,
        random_state=42
    ),

    'Ridge_Meta': RidgeClassifier(),

    'Lasso_Meta': SGDClassifier(
        loss='log_loss',
        penalty='l1',
        max_iter=1000,
        random_state=42
    ),

    'XGBoost_Meta': XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    )
}

# ============================================================
# COMBINATIONS (3 TO 5 MODELS)
# ============================================================

MIN_SIZE = 3
MAX_SIZE = 5

all_models = list(models.keys())

model_combinations = []

for size in range(MIN_SIZE, MAX_SIZE + 1):
    model_combinations.extend(
        list(combinations(all_models, size))
    )

print("\nTOTAL COMBINATIONS:", len(model_combinations))

# ============================================================
# TRAINING LOOP
# ============================================================

results = []

best_acc = 0
best_model = None
best_combo = None
best_meta = None

counter = 1

for combo in model_combinations:

    for meta_name, meta_model in meta_learners.items():

        print("\n================================================")
        print(f"COMBO #{counter}")
        print("Base Models:", combo)
        print("Meta:", meta_name)
        print("================================================")

        estimators = [
            (name, models[name])
            for name in combo
        ]

        model = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_model,
            cv=5,
            n_jobs=-1,
            passthrough=True
        )

        try:

            # ============================================================
            # TRAIN
            # ============================================================

            model.fit(X_train, y_train)

            # ============================================================
            # PREDICT
            # ============================================================

            preds = model.predict(X_test)

            # ============================================================
            # METRICS
            # ============================================================

            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds)
            rec = recall_score(y_test, preds)
            f1 = f1_score(y_test, preds)

            print("Accuracy :", round(acc, 4))
            print("Precision:", round(prec, 4))
            print("Recall   :", round(rec, 4))
            print("F1-score :", round(f1, 4))

            results.append({
                "Base_Models": combo,
                "Meta_Model": meta_name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1": f1
            })

            # ============================================================
            # SAVE BEST MODEL
            # ============================================================

            if acc > best_acc:

                best_acc = acc
                best_model = model
                best_combo = combo
                best_meta = meta_name

        except Exception as e:

            print("FAILED:", e)

        counter += 1

# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

# ============================================================
# TOP 50 RESULTS
# ============================================================

print("\n\n================================================")
print("TOP 50 MODELS (BY ACCURACY)")
print("================================================")

top_50 = results_df.head(50)

for i, row in enumerate(top_50.itertuples(), 1):

    print("\n------------------------------------------------")
    print("RANK:", i)
    print("Base Models:", row.Base_Models)
    print("Meta Model :", row.Meta_Model)
    print("Accuracy   :", round(row.Accuracy, 4))
    print("Precision  :", round(row.Precision, 4))
    print("Recall     :", round(row.Recall, 4))
    print("F1         :", round(row.F1, 4))
    print("------------------------------------------------")

# ============================================================
# BEST MODEL SUMMARY
# ============================================================

print("\n================================================")
print("BEST MODEL")
print("================================================")

print("Base Models:", best_combo)
print("Meta Model :", best_meta)
print("Best Accuracy:", round(best_acc, 4))

# ============================================================
# FINAL EVALUATION
# ============================================================

final_preds = best_model.predict(X_test)

print("\n================================================")
print("CLASSIFICATION REPORT")
print("================================================")

print(classification_report(y_test, final_preds))

print("\n================================================")
print("CONFUSION MATRIX")
print("================================================")

print(confusion_matrix(y_test, final_preds))

# ============================================================
# SAVE MODEL + RESULTS
# ============================================================

joblib.dump(
    best_model,
    "/content/best_stacking_model.pkl"
)

results_df.to_csv(
    "/content/stacking_results.csv",
    index=False
)

print("\n================================================")
print("SAVED FILES")
print("================================================")

print("/content/best_stacking_model.pkl")
print("/content/stacking_results.csv")