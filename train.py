"""Train the XGBoost model locally and save it for the Streamlit app.

Run once (needs SBAnational.csv in this folder):
    python train.py
Writes model/model.joblib and model/metadata.json, which get committed to git.
"""
import json
from pathlib import Path

import joblib
from sklearn.metrics import roc_auc_score

from features import add_features, build_pipeline, load_completed_loans

OUT = Path("model")

df = add_features(load_completed_loans("SBAnational.csv"))
X, y = df.drop(columns=["default"]), df["default"]

# 1) honest evaluation: train on 1991-1997, test on 1998-1999
train = X["ApprovalFY"] < 1998
pipe = build_pipeline().fit(X[train], y[train])
probs = pipe.predict_proba(X[~train])[:, 1]
y_test = y[~train]
auc = roc_auc_score(y_test, probs)
top = y_test.iloc[probs.argsort()[::-1]].head(len(y_test) // 10).mean()
print(f"Test AUC: {auc:.3f} | riskiest 10% defaulted {top:.1%} vs {y_test.mean():.1%} overall")

# 2) final model: refit on every completed loan
pipe = build_pipeline().fit(X, y)

OUT.mkdir(exist_ok=True)
joblib.dump(pipe, OUT / "model.joblib", compress=3)

banks = df["BankName"].value_counts()
naics = (df.dropna(subset=["NaicsCode"])
           .assign(code=lambda d: d["NaicsCode"].astype(int).astype(str))
           .groupby("code")["NaicsDescription"].first().fillna("").to_dict())
states = sorted(set(df["BorrState"].dropna()) | set(df["BankState"].dropna()))

metadata = {
    "base_rate": float(y.mean()),
    "n_loans": int(len(y)),
    "test_auc": round(float(auc), 3),
    "test_top10_default_rate": float(top),
    "test_default_rate": float(y_test.mean()),
    "states": states,
    "processing_methods": df["ProcessingMethod"].value_counts().index.tolist(),
    "business_ages": df["BusinessAge"].value_counts().index.tolist(),
    "banks": sorted(banks[banks >= 20].index.tolist()),
    "naics": dict(sorted(naics.items())),
}
(OUT / "metadata.json").write_text(json.dumps(metadata, indent=1))
print(f"Saved model to {OUT}/ (trained on {len(y):,} loans)")
