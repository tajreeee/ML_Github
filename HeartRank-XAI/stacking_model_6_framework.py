# stacking_model_6_framework.py

import os
import time
import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix

from sklearn.ensemble import (
    StackingClassifier,
    RandomForestClassifier
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.svm import SVC

from lightgbm import LGBMClassifier

# ============================================================
# PATHS
# ============================================================

DATA_PATH = "../Dataset/cleveland.csv"

RESULT_DIR = "../Results"
RESULT_FILE = os.path.join(RESULT_DIR, "heart_rank_results.csv")

os.makedirs(RESULT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

X = df.drop("target", axis=1)
y = df["target"]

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
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# ============================================================
# STACKING MODEL 6
# KNN + LightGBM + Random Forest + Gaussian Process → SVM
# ============================================================

estimators = [

    ("KNN",
     KNeighborsClassifier()),

    ("LightGBM",
     LGBMClassifier(
         n_estimators=100,
         random_state=42
     )),

    ("RandomForest",
     RandomForestClassifier(
         n_estimators=200,
         random_state=42
     )),

    ("GaussianProcess",
     GaussianProcessClassifier(
         random_state=42
     ))

]

model = StackingClassifier(

    estimators=estimators,

    final_estimator=SVC(
        probability=True,
        random_state=42
    ),

    cv=5,
    n_jobs=-1
)

# ============================================================
# TRAINING TIME
# ============================================================

start = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start

# ============================================================
# INFERENCE TIME
# ============================================================

start = time.perf_counter()

pred = model.predict(X_test)

inference_time = (time.perf_counter() - start) / len(X_test)

# ============================================================
# CONFUSION MATRIX
# ============================================================

TN, FP, FN, TP = confusion_matrix(
    y_test,
    pred
).ravel()

# ============================================================
# CLINICAL COST
# ============================================================

FP_COST = 1
FN_COST = 5

clinical_cost = FP * FP_COST + FN * FN_COST

# ============================================================
# UPDATE CSV
# ============================================================

columns = [

    "Model",
    "Category",

    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "AUC",

    "Training_Time",
    "Inference_Time",

    "TN",
    "FP",
    "FN",
    "TP",

    "Clinical_Cost"
]

if os.path.exists(RESULT_FILE):

    results = pd.read_csv(RESULT_FILE)

else:

    results = pd.DataFrame(columns=columns)

results = results[
    results["Model"] != "Stacking-6"
]

results.loc[len(results)] = {

    "Model": "Stacking-6",
    "Category": "Stacking",

    "Accuracy": "",
    "Precision": "",
    "Recall": "",
    "F1": "",
    "AUC": "",

    "Training_Time": training_time,
    "Inference_Time": inference_time,

    "TN": TN,
    "FP": FP,
    "FN": FN,
    "TP": TP,

    "Clinical_Cost": clinical_cost
}

results.to_csv(
    RESULT_FILE,
    index=False
)

# ============================================================
# PRINT
# ============================================================

print("=" * 60)
print("STACKING MODEL 6")
print("=" * 60)

print("Training Time :", training_time)
print("Inference Time:", inference_time)

print("\nConfusion Matrix")
print([[TN, FP],
       [FN, TP]])

print(f"\nTN = {TN}")
print(f"FP = {FP}")
print(f"FN = {FN}")
print(f"TP = {TP}")

print("\nClinical Cost:", clinical_cost)

print("\nSaved:", RESULT_FILE)
