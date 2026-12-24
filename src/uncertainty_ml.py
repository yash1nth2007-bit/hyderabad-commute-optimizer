"""
uncertainty_ml.py  (Member 4)
--------------------------------------
- Module VIII : Uncertainty in AI - Bayesian Network CPT
- Module IX   : Learning Agents - scikit-learn Decision Tree Classifier
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "commute_history.csv"

WEATHER_ENCODING = {"Clear": 0, "Rain": 1, "Heavy_Rain": 2}
FEATURE_COLUMNS = ["weather_code", "peak_hour", "transfers", "fare_inr"]

# Causal Graph: (Weather, Peak_Hour, Mode) -> P(Delay > 10 min)
BAYESIAN_DELAY_CPT: Dict[tuple, float] = {
    ("Clear", False, "Metro"): 0.06,
    ("Clear", False, "Bus"): 0.18,
    ("Clear", False, "Auto"): 0.14,
    ("Clear", True, "Metro"): 0.15,
    ("Clear", True, "Bus"): 0.45,
    ("Clear", True, "Auto"): 0.40,
    ("Rain", False, "Metro"): 0.16,
    ("Rain", False, "Bus"): 0.50,
    ("Rain", False, "Auto"): 0.58,
    ("Rain", True, "Metro"): 0.30,
    ("Rain", True, "Bus"): 0.72,
    ("Rain", True, "Auto"): 0.78,
    ("Heavy_Rain", False, "Metro"): 0.32,
    ("Heavy_Rain", False, "Bus"): 0.76,
    ("Heavy_Rain", False, "Auto"): 0.88,
    ("Heavy_Rain", True, "Metro"): 0.48,
    ("Heavy_Rain", True, "Bus"): 0.88,
    ("Heavy_Rain", True, "Auto"): 0.94,
}


def compute_bayesian_delay_risk(
    weather: str,
    peak_hour: bool,
    mode: str,
    transfers: int = 0,
) -> Dict[str, Any]:
    key = (weather, bool(peak_hour), mode)
    base_prob = BAYESIAN_DELAY_CPT.get(key, 0.25)
    transfer_penalty = 0.04 * max(0, int(transfers))
    final_prob = min(0.98, base_prob + transfer_penalty)

    risk_pct = round(final_prob * 100, 1)
    if risk_pct < 30.0:
        risk_level = "Low"
    elif risk_pct <= 60.0:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "weather": weather,
        "peak_hour": bool(peak_hour),
        "mode": mode,
        "transfers": int(transfers),
        "base_probability": round(base_prob, 3),
        "base_risk_pct": round(base_prob * 100, 1),
        "transfer_penalty_pct": round(transfer_penalty * 100, 1),
        "final_probability": round(final_prob, 3),
        "delay_risk_pct": risk_pct,
        "risk_level": risk_level,
    }


def get_cpt_dataframe() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (weather, peak_hour, mode), prob in BAYESIAN_DELAY_CPT.items():
        rows.append({
            "Weather": weather,
            "Peak Hour": "Yes" if peak_hour else "No",
            "Mode": mode,
            "P(Delay | Parents)": f"{prob:.2f}",
            "Delay Risk %": f"{prob * 100:.0f}%",
        })
    return pd.DataFrame(rows)


def train_delay_classifier(csv_path: Optional[Path | str] = None) -> Dict[str, Any]:
    path = Path(csv_path) if csv_path else DEFAULT_CSV_PATH
    df = pd.read_csv(path)
    df["weather_code"] = df["weather"].map(WEATHER_ENCODING)

    X = df[FEATURE_COLUMNS]
    y = df["delay_category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    feature_importances = {
        col: round(float(imp), 3)
        for col, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
    }

    return {
        "model": model,
        "accuracy": round(float(accuracy), 4),
        "accuracy_pct": round(float(accuracy) * 100, 1),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "total_samples": int(len(df)),
        "classes": list(model.classes_),
        "feature_importances": feature_importances,
        "dataset": df,
    }


def predict_delay_category(
    model_bundle: Dict[str, Any],
    weather: str,
    peak_hour: bool,
    transfers: int,
    fare_inr: float,
) -> Dict[str, Any]:
    model: DecisionTreeClassifier = model_bundle["model"]
    weather_code = WEATHER_ENCODING.get(weather, 0)

    input_df = pd.DataFrame([{
        "weather_code": weather_code,
        "peak_hour": 1 if peak_hour else 0,
        "transfers": int(transfers),
        "fare_inr": float(fare_inr),
    }])

    predicted_label = str(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    prob_dict = {
        str(cls): round(float(prob) * 100, 1)
        for cls, prob in zip(model.classes_, probabilities)
    }

    return {
        "predicted_category": predicted_label,
        "class_probabilities_pct": prob_dict,
        "confidence_pct": prob_dict.get(predicted_label, 0.0),
    }