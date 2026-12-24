# SBA Loan Default Predictor

Predicts the chance that an SBA 7(a) loan is charged off, using an XGBoost model trained on
~291k completed loans approved in fiscal years 1991–1999. Trained on 1991–1997 and tested
on 1998–1999, it reaches an AUC of 0.634. The 10% of test loans it ranks riskiest default
25.6% of the time, against 13.8% overall.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app (loads the saved model) |
| `features.py` | Shared cleaning, feature engineering and model pipeline |
| `train.py` | Trains the model and writes `model/` (run locally) |
| `model/` | Trained model + dropdown options/metrics (committed) |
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
