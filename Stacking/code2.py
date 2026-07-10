from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.ensemble import StackingClassifier
import pandas as pd

print("\n================================================")
print("TOP 20 METRICS (NO FULL RETRAIN LOOP)")
print("================================================")

top_20 = results_df.head(20)

metrics = []

for i, row in top_20.iterrows():

    combo = row["Base_Models"]
    meta_name = row["Meta_Model"]

    print(f"\nModel {i}")

    # rebuild ONLY this model
    estimators = [(name, models[name]) for name in combo]

    model = StackingClassifier(
        estimators=estimators,
        final_estimator=meta_learners[meta_name],
        cv=5,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    print("Accuracy :", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall   :", round(rec, 4))
    print("F1 Score :", round(f1, 4))

    metrics.append({
        "Base_Models": combo,
        "Meta_Model": meta_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1
    })

metrics_df = pd.DataFrame(metrics)
metrics_df = metrics_df.sort_values(by="F1", ascending=False)

print("\n\n================================================")
print("TOP 20 SORTED BY F1 SCORE")
print("================================================")

print(metrics_df)