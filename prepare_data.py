# Step 1 of 3: load, clean, and split the data, then save the splits to disk.
# Run this once (or again whenever you change the cleaning / feature steps).
#
# Frame the problem
# A machine learning model to predict whether a SBA loan will default or not
import os
import pandas as pd
from sklearn.model_selection import train_test_split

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

# --- save the splits so train.py and evaluate.py can load them ---
os.makedirs("data", exist_ok=True)
X_train.to_pickle("data/X_train.pkl")
X_test.to_pickle("data/X_test.pkl")
y_train.to_pickle("data/y_train.pkl")
y_test.to_pickle("data/y_test.pkl")
print("Saved splits to data/:", X_train.shape, X_test.shape)
