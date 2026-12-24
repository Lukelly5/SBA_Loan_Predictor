"""Shared data cleaning, feature engineering and model pipeline.

Used by train.py (to fit the model) and app.py (to turn a user's form input
into the same features the model was trained on).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBClassifier

NUM_COLS = ["GrossApproval", "SBAGuaranteedApproval",
            "JobsSupported", "is_franchise", "guarantee_pct"]
CAT_COLS = ["BorrState", "BankState", "ProcessingMethod",
            "BusinessAge", "naics_sector"]
RATE_COLS = ["bank", "naics_code", "zip3"]

# raw columns the model needs (everything else in the CSV is leaky or unused)
RAW_COLS = ["GrossApproval", "SBAGuaranteedApproval", "JobsSupported",
            "FranchiseCode", "BorrState", "BankState", "ProcessingMethod",
            "BusinessAge", "NaicsCode", "BankName", "BorrZip"]


def load_completed_loans(path="SBAnational.csv"):
    """Read the SBA CSV and keep only loans that finished (paid off or charged off)."""
    cols = RAW_COLS + ["LoanStatus", "ApprovalFY", "NaicsDescription"]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df = df[df["LoanStatus"].isin(["P I F", "CHGOFF"])].copy()
    # 1 if charged off, 0 if paid off
    df["default"] = (df["LoanStatus"] == "CHGOFF").astype(int)
    df["is_franchise"] = df["FranchiseCode"].notna().astype(int)
    return df


def add_features(df):
    """Build the engineered columns. Expects `is_franchise` to already exist."""
    df = df.copy()
    df["naics_sector"] = (df["NaicsCode"] // 10000).astype("Int64").astype(str)
    # share of the loan that SBA guarantees
    df["guarantee_pct"] = df["SBAGuaranteedApproval"] / df["GrossApproval"]
    # detailed categories: each becomes its past default rate (TargetEncoder)
    df["bank"] = df["BankName"].fillna("Unknown").astype(str)
    df["naics_code"] = df["NaicsCode"].fillna(0).astype(int).astype(str)
    df["zip3"] = df["BorrZip"].astype(str).str.zfill(5).str[:3]
    return df


MODELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

# plain-English names for the inputs, used to explain logistic regression predictions
LABELS = {
    "GrossApproval": "Loan amount",
    "SBAGuaranteedApproval": "SBA-guaranteed amount",
    "JobsSupported": "Jobs supported",
    "is_franchise": "Franchise",
    "guarantee_pct": "Share guaranteed by SBA",
    "BorrState": "Borrower state",
    "BankState": "Bank state",
    "ProcessingMethod": "Processing method",
    "BusinessAge": "Business age",
    "naics_sector": "Industry sector",
    "bank": "Lender's track record",
    "naics_code": "Industry's track record",
    "zip3": "Area's track record (ZIP)",
}


def make_model(name):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=20,
                                      random_state=42, n_jobs=-1)
    if name == "xgboost":
        return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.5,
                             min_child_weight=20, reg_lambda=5, random_state=42)
    raise ValueError(f"unknown model: {name}")


def build_pipeline(name="xgboost"):
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
        ("rate", TargetEncoder(target_type="binary", random_state=42), RATE_COLS),
    ])
    return Pipeline([("prep", preprocess), ("model", make_model(name))])


def input_groups(pipe):
    """For each transformed column, which original input it came from."""
    prep = pipe.named_steps["prep"]
    onehot = prep.named_transformers_["cat"].named_steps["onehot"]
    groups = list(NUM_COLS)
    for col, cats in zip(CAT_COLS, onehot.categories_):
        groups += [col] * len(cats)
    return groups + list(RATE_COLS)


def explain_logistic(pipe, X_row, avg_transformed):
    """Split a logistic regression prediction into one contribution per input.

    log-odds(loan) - log-odds(average loan) = sum of coef * (x - average x),
    so the contributions add up exactly to how far this loan is from average.
    Positive = raises default risk, negative = lowers it.
    """
    x = pipe.named_steps["prep"].transform(X_row)
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    coef = pipe.named_steps["model"].coef_[0]
    contrib = pd.Series(coef * (x - avg_transformed)).groupby(input_groups(pipe)).sum()
    return contrib.rename(index=LABELS).sort_values(key=abs, ascending=False)
