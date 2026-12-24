# This script is my original work and then I split it up into different files.
# Frame the problem
# A machine learning model to predict whether a SBA loan will default or not
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

df = pd.read_csv('SBAnational.csv', low_memory=False)


# print(df.shape)
# df.info()
# df.head()
# print(df["LoanStatus"].value_counts())


# keep only loans that actually finished: paid off or charged off
df = df[df["LoanStatus"].isin(["P I F", "CHGOFF"])].copy()

df["is_franchise"] = df["FranchiseCode"].notna().astype(int)

# 1 if charged off, 0 if paid off
df["default"] = (df["LoanStatus"] == "CHGOFF").astype(int)

# print(df.groupby("RevolverStatus")["default"].agg(["mean", "size"]))
# print(df.groupby("CollateralInd")["default"].agg(["mean", "size"]))
# print(df.groupby("BusinessType")["default"].agg(["mean", "size"]))


# Leaky Data: drop columns that are leaky and would not be known at the time of loan origination and could help the model cheat
# LoanStatus is the label itself (default was built from it), so it must go too
leaky = ["LoanStatus", "PaidInFullDate", "ChargeOffDate", "GrossChargeOffAmount",
         "SoldSecMrktInd", "FirstDisbursementDate","CollateralInd"]
df = df.drop(columns=leaky)

# look for columns that have little non-null values
# print(df.info())

# Find columns with the same value or a unique label per loan
# print(df.nunique().sort_values())
# 0 means completely empty
# 1 means every row has the same value
# a number close to the row count means nearly every loan has its own unique value

# Bad Data: drop columns that are not useful (mostly null) and don't help the prediction
# also drop columns that have a lot of unique values but would not be useful for training (borrStreet and name)
bad = ["AsOfDate", "BorrStreet", "BorrName", "InitialInterestRate",
        "FixedorVariableInterestInd", "FranchiseCode","FranchiseName",
        "Program","BankFDICNumber", "BankName", "BankStreet",
        "BankNCUANumber","LocationID",
       ]
df = df.drop(columns=bad)

# print(df.info())

duplicate_cols = ["ApprovalDate", "ProjectState","NaicsDescription",]

df = df.drop(columns=duplicate_cols)

# print(df.info())

# zip codes are specific but there are only a few loans per zip code so the model can't learn whether a zip is risky

drop = ["BorrZip", "BankZip", "SBADistrictOffice", "BorrCity",
        "BankCity","ProjectCounty","CongressionalDistrict"]

df = df.drop(columns=drop)

# print(df.info())

df["naics_sector"] = (df["NaicsCode"] // 10000).astype("Int64").astype(str)

# only about 12% of loans defaulted so we want to keep that when we split the data
X = df.drop(columns=["default"]) # what the model is allowed to see and train on
y = df["default"] # answer key

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y)

# shows the percentage of loans that defaulted in the training and test sets
# print(y_train.mean(), y_test.mean())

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

# Do odd terms (not whole years) default far more often? u
whole_years = X["TermInMonths"] % 12 == 0
print(y.groupby(whole_years).agg(["mean", "size"]))

def test_auc(nums, train, test):
    prep = ColumnTransformer([("num", num_pipe, nums), ("cat", cat_pipe, cat_cols)])
    p = Pipeline([("prep", prep),
                  ("model", XGBClassifier(n_estimators=100, random_state=42))])
    p.fit(X.loc[train], y.loc[train])
    return round(roc_auc_score(y.loc[test], p.predict_proba(X.loc[test])[:, 1]), 3)

no_term = [c for c in num_cols if c != "TermInMonths"]
cutoff = X["ApprovalFY"].quantile(0.8)
old = X.index[X["ApprovalFY"] < cutoff]
new = X.index[X["ApprovalFY"] >= cutoff]

print("Random split, no term:", test_auc(no_term, X_train.index, X_test.index))
print("Time split, with term:", test_auc(num_cols, old, new))
print("Time split, no term:  ", test_auc(no_term, old, new))