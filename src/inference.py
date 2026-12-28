
import joblib
import json
import numpy as np
import pandas as pd

from pathlib import Path


# Load saved model artifacts
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "model.pkl")

preprocessor = joblib.load(
    MODEL_DIR / "preprocessing.pkl"
)

with open(MODEL_DIR / "model_config.json", "r") as file:
    config = json.load(file)


# Required input fields
FEATURES = config["features"]

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

VALID_TYPES = ["L", "M", "H"]


def predict_machine_failure(readings):

    # Check input format
    if not isinstance(readings, dict):
        raise ValueError("Input must be a dictionary.")

    # Check missing fields
    missing = [
        feature for feature in FEATURES
        if feature not in readings
    ]

    if missing:
        raise ValueError(
            f"Missing required fields: {missing}"
        )

    # Validate machine type
    if readings["Type"] not in VALID_TYPES:
        raise ValueError(
            "Unsupported machine Type. Use L, M or H."
        )

    # Validate numerical fields
    validated = {}

    for feature in NUMERIC_FEATURES:

        try:
            value = float(readings[feature])

        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be numeric."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{feature} must be a finite number."
            )

        validated[feature] = value

    # Construct input in the correct feature order
    input_data = {
        "Type": readings["Type"],
        **validated
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    # Apply saved preprocessing
    processed_input = preprocessor.transform(input_df)

    # Generate model score
    model_score = float(
        model.predict_proba(processed_input)[0, 1]
    )

    # Apply saved threshold
    threshold = config["classification_threshold"]

    prediction = int(model_score >= threshold)

    return {
        "predicted_class": prediction,
        "prediction_label": (
            "Failure" if prediction == 1
            else "No Failure"
        ),
        "model_version": config["model_version"],
        "model_score": round(model_score, 4),
        "threshold": threshold
    }
