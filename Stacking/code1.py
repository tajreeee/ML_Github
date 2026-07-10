# ============================================================
# HEART DISEASE STACKING ENSEMBLE
# FULL CORRECTED VERSION
# ============================================================

# ============================================================
# INSTALL REQUIRED LIBRARIES (RUN FIRST IN COLAB)
# ============================================================

# Uncomment these if needed

!pip install lightgbm
!pip install catboost

# ============================================================
# IMPORT LIBRARIES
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
    classification_report,
    confusion_matrix
)

# ============================================================
# BASE MODELS
# ============================================================

from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessClassifier
from catboost import CatBoostClassifier

# ============================================================
# STACKING
# ============================================================

from sklearn.ensemble import StackingClassifier

# ============================================================
# LOAD DATASET
# ============================================================

# CHANGE FILE NAME IF NEEDED

df = pd.read_csv('/content/cleveland.csv')

# ============================================================
# DATASET INFO
# ============================================================

print("\n================ DATASET INFO ================")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

# ============================================================
# TARGET COLUMN
# ============================================================

# IMPORTANT:
# In your dataset:
# target = 0 -> No Heart Disease
# target = 1 -> Heart Disease

# NO NEED TO CHANGE ANYTHING

target_column = 'target'

# ============================================================
# FEATURES AND TARGET
# ============================================================

X = df.drop(columns=[target_column])
y = df[target_column]

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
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
# DEFINE BASE MODELS
# ============================================================

models = {

    'KNN': KNeighborsClassifier(
        n_neighbors=5
    ),

    'DNN_MLP': MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=1000,
        random_state=42
    ),

    'AdaBoost': AdaBoostClassifier(
        n_estimators=100,
        random_state=42
    ),

    'LogisticRegression': LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    'QDA': QuadraticDiscriminantAnalysis(),

    'LightGBM': LGBMClassifier(
        n_estimators=100,
        random_state=42
    ),

    'RandomForest': RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    'SVM': SVC(
        probability=True,
        kernel='rbf',
        random_state=42
    ),

    'GaussianProcess': GaussianProcessClassifier(
        random_state=42
    ),

    'CatBoost': CatBoostClassifier(
        iterations=100,
        verbose=0,
        random_state=42
    )
}

# ============================================================
# META LEARNERS
# ============================================================

# These are the TOP models used as meta models

meta_learners = {

    'LogisticRegression_Meta': LogisticRegression(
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
    )
}

# ============================================================
# BEST META MODEL RECOMMENDATION
# ============================================================

print("\n================================================")
print("META MODEL RECOMMENDATION")
print("================================================")

print("""
1. LogisticRegression_Meta
   BEST OVERALL for stacking.
   Recommended for medical datasets.
   Stable and less overfitting.

2. RandomForest_Meta
   Good for nonlinear patterns.
   May overfit on small datasets.

3. SVM_Meta
   Powerful but slower.
   Works well on complex boundaries.

RECOMMENDED:
Use LogisticRegression_Meta
""")

# ============================================================
# COMBINATION SIZE
# ============================================================

# CHANGE THIS VALUE:
# 3 = combinations of 3 models
# 4 = combinations of 4 models
# 5 = combinations of 5 models

COMBINATION_SIZE = 4

# ============================================================
# CREATE MODEL COMBINATIONS
# ============================================================

all_model_names = list(models.keys())

model_combinations = list(
    combinations(all_model_names, COMBINATION_SIZE)
)

print("\n================================================")
print("TOTAL COMBINATIONS")
print("================================================")

print(len(model_combinations))

# ============================================================
# STORE RESULTS
# ============================================================

results = []

best_accuracy = 0
best_combo = None
best_meta = None
best_model = None

# ============================================================
# TEST ALL COMBINATIONS
# ============================================================

counter = 1

for combo in model_combinations:

    for meta_name, meta_model in meta_learners.items():

        print("\n================================================")
        print(f"Combination #{counter}")

        print("\nBase Models:")
        for m in combo:
            print("-", m)

        print("\nMeta Learner:")
        print(meta_name)

        print("================================================")

        # ====================================================
        # CREATE ESTIMATORS
        # ====================================================

        estimators = []

        for model_name in combo:

            estimators.append(
                (model_name, models[model_name])
            )

        # ====================================================
        # STACKING MODEL
        # ====================================================

        stacking_model = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_model,
            cv=5,
            n_jobs=-1,
            passthrough=False
        )

        try:

            # =================================================
            # TRAIN MODEL
            # =================================================

            stacking_model.fit(X_train, y_train)

            # =================================================
            # PREDICT
            # =================================================

            y_pred = stacking_model.predict(X_test)

            # =================================================
            # ACCURACY
            # =================================================

            acc = accuracy_score(y_test, y_pred)

            print(f"\nAccuracy: {acc:.4f}")

            # =================================================
            # STORE RESULTS
            # =================================================

            results.append({

                'Base_Models': combo,
                'Meta_Model': meta_name,
                'Accuracy': acc
            })

            # =================================================
            # TRACK BEST MODEL
            # =================================================

            if acc > best_accuracy:

                best_accuracy = acc
                best_combo = combo
                best_meta = meta_name
                best_model = stacking_model

        except Exception as e:

            print("\nFAILED:", e)

        counter += 1

# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by='Accuracy',
    ascending=False
)

# ============================================================
# SHOW TOP RESULTS
# ============================================================

print("\n\n================================================")
print("TOP 20 STACKING COMBINATIONS")
print("================================================")

print(results_df.head(20))

# ============================================================
# BEST MODEL
# ============================================================

print("\n\n================================================")
print("BEST STACKING MODEL")
print("================================================")

print("\nBase Models Used:")

for model_name in best_combo:
    print("-", model_name)

print("\nMeta Learner Used:")
print(best_meta)

print("\nBest Accuracy:")
print(round(best_accuracy, 4))

# ============================================================
# EVALUATE BEST MODEL
# ============================================================

print("\n================================================")
print("BEST MODEL EVALUATION")
print("================================================")

best_predictions = best_model.predict(X_test)

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    best_predictions
))

print("\nConfusion Matrix:\n")

print(confusion_matrix(
    y_test,
    best_predictions
))

# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    '/content/stacking_results.csv',
    index=False
)

print("\n================================================")
print("RESULTS SAVED")
print("================================================")

print("/content/stacking_results.csv")

# ============================================================
# SAVE BEST MODEL
# ============================================================

import joblib

joblib.dump(
    best_model,
    '/content/best_stacking_model.pkl'
)

print("\n================================================")
print("BEST MODEL SAVED")
print("================================================")

print("/content/best_stacking_model.pkl")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n================================================")
print("FINAL SUMMARY")
print("================================================")

print("\nTarget Column:")
print("target")

print("\nTarget Meaning:")
print("0 = No Heart Disease")
print("1 = Heart Disease")

print("\nBest Base Model Combination:")
for model_name in best_combo:
    print("-", model_name)

print("\nBest Meta Model:")
print(best_meta)

print("\nBest Accuracy:")
print(round(best_accuracy, 4))