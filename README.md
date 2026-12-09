# Bank Marketing Subscription Prediction (Set E)

This project predicts whether a bank client will subscribe to a term deposit (`y = yes` or `no`) **before** placing a marketing call. Because the prediction happens pre-call, post-call features like `duration` are excluded from the model.

## Project Files

- `training.ipynb` - EDA, stratified split, preprocessing pipeline, 5-fold CV, test evaluation, thresholding, error analysis, and saving `model.joblib`.
- `predict.py` - CLI script to predict `yes`/`no` and probability from a customer record (without `duration`).
- `app.py` - FastAPI `/predict` and `/health` endpoints (optional bonus).
- `model.joblib` - Saved preprocessing + Random Forest pipeline.
- `example_input.json` - Sample customer record with the 19 allowed pre-call features.
- `model_comparison.csv` - Saved 5-fold CV and held-out test metrics.
- `figures/` - Saved EDA, confusion matrix, PR curve, and threshold plots.
- `requirements.txt` - Python dependencies.

## Setup

Requires Python 3.10 or later (tested on Python 3.11.6, CPU only).

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Train and Evaluate

Open `training.ipynb` in Jupyter / VS Code and run all cells, or execute from the terminal:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace training.ipynb
```

If `data/bank-additional/bank-additional.csv` is not present locally, the notebook downloads it automatically from the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).

### 2. Predict via CLI (`predict.py`)

```bash
python predict.py --input example_input.json
```

With a custom decision threshold:

```bash
python predict.py --input example_input.json --threshold 0.40
```

Sample output:

```json
{
  "prediction": "no",
  "probability_yes": 0.4291,
  "probability_no": 0.5709,
  "threshold": 0.5
}
```

### 3. Predict via FastAPI (`app.py`, Optional Bonus)

Start the API server:

```bash
uvicorn app:app --reload
```

Send a `POST` request to `http://127.0.0.1:8000/predict` using `example_input.json` (or open `http://127.0.0.1:8000/docs`).

## Dataset & Preprocessing Notes

- **Source:** UCI Machine Learning Repository (`bank-additional.csv`, 4,119 rows, 20 input features + `y`).
- **Class imbalance:** 3,668 `no` (89.05%) vs 451 `yes` (10.95%).
- **Missing / unusual values:** 0 `NaN`s and 0 duplicate rows. Missing categories are stored as `"unknown"` (e.g., `default`: 803 rows, `education`: 167 rows), which we keep as a valid category. `pdays = 999` means the client was not contacted in a previous campaign (96.12% of rows).
- **Leakage prevention:** `duration` is dropped before splitting. All imputation, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` live inside a `ColumnTransformer` + `Pipeline`, fitted only on training folds during 5-fold `StratifiedKFold(shuffle=True, random_state=42)` and the 80/20 stratified train/test split (`random_state=42`).

## Results Summary

### 5-Fold CV (Training Set, n = 3,295)

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC | Avg Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (Regularized + Balanced) | 0.8659 | 0.4194 | 0.5764 | 0.4847 | 0.7790 | 0.4471 |
| Logistic Regression | 0.8986 | 0.5956 | 0.2327 | 0.3309 | 0.7698 | 0.4308 |
| Logistic Regression (Balanced) | 0.8161 | 0.3233 | 0.6180 | 0.4237 | 0.7666 | 0.4262 |
| Random Forest (Default) | 0.8959 | 0.5615 | 0.2245 | 0.3191 | 0.7581 | 0.4173 |
| Dummy (most_frequent) | 0.8904 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1096 |

### Held-Out Test Set (n = 824; 90 yes, 734 no)

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC | Avg Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Regularized + Balanced)** | **0.8762** | **0.4455** | **0.5444** | **0.4900** | **0.7791** | **0.4400** |
| Logistic Regression | 0.8993 | 0.6522 | 0.1667 | 0.2655 | 0.7682 | 0.4192 |
| Logistic Regression (Balanced) | 0.8337 | 0.3423 | 0.5667 | 0.4268 | 0.7599 | 0.4091 |
| Random Forest (Default) | 0.9005 | 0.6429 | 0.2000 | 0.3051 | 0.7487 | 0.4079 |
| Dummy (most_frequent) | 0.8908 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1092 |

- **Why accuracy is misleading:** The Dummy baseline predicts `no` for everyone and still gets 89.08% test accuracy, while catching 0 subscribers (`recall = 0.0000`).
- **Why Random Forest (Regularized + Balanced) was chosen:** Adding `max_depth=8`, `min_samples_leaf=5`, and `class_weight="balanced_subsample"` stops the default Random Forest from overfitting and gives the best Average Precision, ROC-AUC, and class-`yes` F1.
- **Threshold vs outreach workload:** At `0.50`, the model flags 110 / 824 clients (13.3% workload) with 44.5% precision and 54.4% recall. Lowering the threshold to `0.40` increases outreach to 20.4% (168 calls) and raises recall to 64.4%, while raising it to `0.60` drops outreach to 9.5% (78 calls) with 48.7% precision.
- **Error analysis:** Test confusion matrix (`threshold=0.50`): `TN=673, FP=61, FN=41, TP=49`. High-confidence false positives (e.g., row 673, `prob_yes=0.9033`, actual `no`) have prior campaign success and low `euribor3m`, while low-confidence false negatives (e.g., row 997, `prob_yes=0.1738`, actual `yes`) have cold-outreach traits (`telephone`, `may`, `poutcome=nonexistent`, high `euribor3m`), showing the natural limit without post-call features.

## Special Reasoning Question

**What is the difference between a feature that is correlated with the target and a feature that is unavailable at the time of prediction?**

A correlated feature is legitimately available before the decision is made (such as `poutcome` or `euribor3m`) and helps generalize to new cases. A feature that is unavailable at prediction time (such as `duration`, which only exists after the call ends) introduces post-event leakage: it looks strongly predictive during training, but cannot be provided when choosing which customers to call in production.

## Known Limitations

- The macroeconomic columns (`euribor3m`, `nr.employed`, `emp.var.rate`) come from 2008–2010 Portugal, so the model would need retraining under different economic conditions.
- `campaign` includes the last contact in the historical log; during live pre-call scoring, it must be set to the planned attempt number.
- Unseen categorical values do not crash `predict.py` or `/predict` because `OneHotEncoder(handle_unknown="ignore")` encodes them as zeros, though they carry no learned signal.
