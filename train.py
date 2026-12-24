# Step 2 of 3: build the pipelines, train them, and save the fitted models to disk.
# Run this after prepare_data.py. Only re-run it when you change the models or preprocessing.
import os
import joblib
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# --- load the splits saved by prepare_data.py ---
X_train = pd.read_pickle("data/X_train.pkl")
X_test = pd.read_pickle("data/X_test.pkl")
y_train = pd.read_pickle("data/y_train.pkl")
y_test = pd.read_pickle("data/y_test.pkl")

# handles the the yes/no for business type column


cat_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

num_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])



num_cols = ["GrossApproval", "SBAGuaranteedApproval", "TermInMonths",
            "JobsSupported", "ApprovalFY", "is_franchise"]
cat_cols = ["BorrState", "BankState", "ProcessingMethod", "BusinessType",
            "BusinessAge", "RevolverStatus", "naics_sector"]

# this pipeline sends each column to the appropriate pipeline (categorical or numerical) and
# then combines the results into a single array for the model to train on
preprocess = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])

pipe_lr = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=1000)),
])

pipe_rf = Pipeline([
    ("prep", preprocess),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
])

pipe_xgb = Pipeline([
    ("prep", preprocess),
    ("model", XGBClassifier(n_estimators=100, random_state=42)),
])

for pipe in [pipe_lr, pipe_rf, pipe_xgb]:
        pipe.fit(X_train, y_train)
        print(pipe.score(X_test, y_test))

models = {
    "Logistic Regression": pipe_lr,
    "Random Forest": pipe_rf,
    "XGBoost": pipe_xgb,
}

# --- save the fitted models so evaluate.py can use them without retraining ---
os.makedirs("models", exist_ok=True)
joblib.dump(models, "models/models.joblib", compress=3)
print("Saved trained models to models/models.joblib")
