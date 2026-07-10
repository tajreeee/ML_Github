# stacking_model_7_framework.py
import os,time,warnings
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import StackingClassifier,RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from lightgbm import LGBMClassifier

DATA_PATH="../Dataset/cleveland.csv"
RESULT_DIR="../Results"
RESULT_FILE=os.path.join(RESULT_DIR,"heart_rank_results.csv")
os.makedirs(RESULT_DIR,exist_ok=True)

df=pd.read_csv(DATA_PATH)
X=df.drop("target",axis=1)
y=df["target"]

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y)

prep=Pipeline([
    ("imputer",SimpleImputer(strategy="mean")),
    ("scaler",StandardScaler())
])
X_train=prep.fit_transform(X_train)
X_test=prep.transform(X_test)

estimators=[
    ("KNN",KNeighborsClassifier()),
    ("QDA",QuadraticDiscriminantAnalysis()),
    ("LightGBM",LGBMClassifier(n_estimators=100,random_state=42)),
    ("RandomForest",RandomForestClassifier(n_estimators=200,random_state=42))
]

model=StackingClassifier(
    estimators=estimators,
    final_estimator=RandomForestClassifier(n_estimators=100,random_state=42),
    cv=5,
    n_jobs=-1
)

t=time.perf_counter()
model.fit(X_train,y_train)
training_time=time.perf_counter()-t

t=time.perf_counter()
pred=model.predict(X_test)
inference_time=(time.perf_counter()-t)/len(X_test)

TN,FP,FN,TP=confusion_matrix(y_test,pred).ravel()
clinical_cost=FP+5*FN

cols=["Model","Category","Accuracy","Precision","Recall","F1","AUC",
      "Training_Time","Inference_Time","TN","FP","FN","TP","Clinical_Cost"]

results=pd.read_csv(RESULT_FILE) if os.path.exists(RESULT_FILE) else pd.DataFrame(columns=cols)
results=results[results["Model"]!="Stacking-7"]

results.loc[len(results)]={
    "Model":"Stacking-7",
    "Category":"Stacking",
    "Accuracy":"","Precision":"","Recall":"","F1":"","AUC":"",
    "Training_Time":training_time,
    "Inference_Time":inference_time,
    "TN":TN,"FP":FP,"FN":FN,"TP":TP,
    "Clinical_Cost":clinical_cost
}

results.to_csv(RESULT_FILE,index=False)

print("="*60)
print("STACKING MODEL 7")
print("="*60)
print("Training Time :",training_time)
print("Inference Time:",inference_time)
print("Confusion Matrix")
print([[TN,FP],[FN,TP]])
print(f"TN={TN}, FP={FP}, FN={FN}, TP={TP}")
print("Clinical Cost:",clinical_cost)
print("Saved:",RESULT_FILE)
