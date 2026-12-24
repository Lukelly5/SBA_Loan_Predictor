# Step 3 of 3: load the saved models and test data, then print the metrics.
# Run this as often as you like; it does NOT retrain anything.
import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

# --- load the test split and the trained models ---
X_test = pd.read_pickle("data/X_test.pkl")
y_test = pd.read_pickle("data/y_test.pkl")
models = joblib.load("models/models.joblib")
pipe_xgb = models["XGBoost"]

for name, pipe in models.items():
       probs = pipe.predict_proba(X_test)[:, 1]   # each loan's predicted chance of default
       preds = pipe.predict(X_test)                # yes/no, using a 50% cutoff
       print(f"===== {name} =====")
       print("AUC:", round(roc_auc_score(y_test, probs), 3))
       print(confusion_matrix(y_test, preds))
       print(classification_report(y_test, preds, digits=3))

names = pipe_xgb.named_steps["prep"].get_feature_names_out()
imps = pipe_xgb.named_steps["model"].feature_importances_
print(pd.Series(imps, index=names).sort_values(ascending=False).head(10))
