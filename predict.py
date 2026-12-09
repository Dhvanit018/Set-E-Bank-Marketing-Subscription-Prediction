import argparse
import json
import math
from pathlib import Path

import joblib
import pandas as pd

NUMERIC_BOUNDS = {
    "age": (18, 120),
    "campaign": (1, 200),
    "pdays": (0, 999),
    "previous": (0, 200),
    "emp.var.rate": (-20, 20),
    "cons.price.idx": (50, 200),
    "cons.conf.idx": (-100, 100),
    "euribor3m": (0, 30),
    "nr.employed": (1000, 20000),
}

CAT_COLS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

NUM_COLS = list(NUMERIC_BOUNDS.keys())
ALLOWED_FEATURES = NUM_COLS + CAT_COLS
DEFAULT_MODEL = Path(__file__).resolve().parent / "model.joblib"


def validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("Input must be a JSON object.")

    if "duration" in record:
        raise ValueError("'duration' is a post-call leakage feature and cannot be used here.")

    missing = [col for col in ALLOWED_FEATURES if col not in record]
    if missing:
        raise ValueError(f"Missing fields: {missing}")

    extra = [col for col in record if col not in ALLOWED_FEATURES]
    if extra:
        raise ValueError(f"Unexpected fields: {extra}")

    row = {}
    for col in NUM_COLS:
        val = record[col]
        if isinstance(val, bool) or val is None:
            raise ValueError(f"'{col}' must be a number, got {val!r}")
        try:
            num = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"'{col}' must be a number, got {val!r}")

        low, high = NUMERIC_BOUNDS[col]
        if not math.isfinite(num) or not (low <= num <= high):
            raise ValueError(f"'{col}'={num} must be between {low} and {high}")
        row[col] = num

    for col in CAT_COLS:
        val = record[col]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"'{col}' must be a non-empty string, got {val!r}")
        row[col] = val.strip()

    return pd.DataFrame([row], columns=ALLOWED_FEATURES)


def predict_record(record, model_path=DEFAULT_MODEL, threshold=0.5, pipeline=None):
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be between 0 and 1.")

    if pipeline is None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Run training.ipynb first.")
        pipeline = joblib.load(model_path)

    df_in = validate_record(record)
    probs = pipeline.predict_proba(df_in)[0]
    prob_no = float(probs[0])
    prob_yes = float(probs[1])

    return {
        "prediction": "yes" if prob_yes >= threshold else "no",
        "probability_yes": round(prob_yes, 4),
        "probability_no": round(prob_no, 4),
        "threshold": threshold,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict term deposit subscription (no duration needed).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="Path to JSON input file")
    group.add_argument("--json", type=str, help="Inline JSON input string")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to model.joblib")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold (default: 0.5)")
    args = parser.parse_args()

    text = args.input.read_text(encoding="utf-8") if args.input else args.json
    record = json.loads(text)
    result = predict_record(record, model_path=args.model, threshold=args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
