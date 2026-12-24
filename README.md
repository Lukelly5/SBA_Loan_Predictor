# SBA Loan Default Predictor

Predicts the chance that an SBA 7(a) loan is charged off. The app lets you choose among
three models, each trained on ~291k completed loans approved in fiscal years 1991–1999.
Logistic Regression also shows which inputs raised or lowered a loan's risk, so a lender
can explain a decision.

Each model was trained on 1991–1997 loans and tested on 1998–1999 loans (13.8% of which defaulted):

| Model | Test AUC | Riskiest 10% defaulted |
|---|---|---|
| Logistic Regression | 0.581 | 24.5% |
| Random Forest | 0.637 | 25.9% |
| XGBoost | 0.634 | 25.6% |

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app (loads the saved models) |
| `features.py` | Shared cleaning, feature engineering, model pipelines and the Logistic Regression explanation |
| `train.py` | Trains all three models and writes `model/` (run locally) |
| `model/` | Trained models + dropdown options/metrics (committed) |
| `loan_predictor.py` | Original exploration script comparing LR / RF / XGBoost |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain
`SBAnational.csv` is too large for GitHub, so it isn't in the repo. Download the SBA 7(a)
loan data, put the CSV in this folder, then run:
```bash
python train.py
```
Commit the updated `model/` folder afterward.

## Deploy (Streamlit Community Cloud, free)
1. Push this repo to GitHub, including `model/`.
2. Go to https://share.streamlit.io and choose **Create app**, then deploy from GitHub.
3. Choose this repo, branch `main`, main file `app.py`.
4. Under **Advanced settings**, set Python to **3.13**, the version the model was trained with.
5. Click **Deploy** and share the URL.
