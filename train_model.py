"""Training and inference helpers for the CreditWise Loan Approval System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "loan_approval_data.csv"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
ARTIFACTS_PATH = MODELS_DIR / "creditwise_models.joblib"

TARGET_COL = "Loan_Approved"
ID_COL = "Applicant_ID"

BASE_NUMERIC_COLS = [
    "Applicant_Income",
    "Coapplicant_Income",
    "Age",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
]

ENGINEERED_NUMERIC_COLS = [
    "Applicant_Income",
    "Coapplicant_Income",
    "Age",
    "Dependents",
    "Existing_Loans",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
    "DTI_Ratio_sq",
    "Credit_Score_sq",
]

ORDINAL_COLS = ["Education_Level"]
ONEHOT_COLS = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category",
]
ALL_FEATURE_COLS = BASE_NUMERIC_COLS + ORDINAL_COLS + ONEHOT_COLS

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "Gaussian Naive Bayes (Engineered)": {
        "engineered": True,
        "estimator": lambda: GaussianNB(),
        "description": (
            "Gaussian Naive Bayes trained with squared DTI_Ratio and Credit_Score "
            "features (matching the notebook's feature engineering experiment)."
        ),
    },
    "Gaussian Naive Bayes": {
        "engineered": False,
        "estimator": lambda: GaussianNB(),
        "description": (
            "Gaussian Naive Bayes trained on all baseline applicant and loan features."
        ),
    },
    "Logistic Regression": {
        "engineered": False,
        "estimator": lambda: LogisticRegression(max_iter=1000, random_state=42),
        "description": (
            "Regularized linear classifier offering strong recall, F1, and calibrated probabilities."
        ),
    },
    "KNN (n_neighbors=5)": {
        "engineered": False,
        "estimator": lambda: KNeighborsClassifier(n_neighbors=5),
        "description": (
            "Instance-based K-Nearest Neighbors classifier using standardized feature distances."
        ),
    },
}


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the loan approval CSV dataset."""
    return pd.read_csv(data_path)


def prepare_features(df: pd.DataFrame, engineered: bool = False) -> pd.DataFrame:
    """Select and optionally engineer input features for training or inference."""
    out = df[ALL_FEATURE_COLS].copy()

    # Coerce numeric columns cleanly even if values arrive as ints/strings
    for col in BASE_NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if engineered:
        # Compute squared terms after missing-value fallback inside pipeline safety:
        # leave NaNs as NaN so SimpleImputer inside the pipeline handles them cleanly.
        out["DTI_Ratio_sq"] = out["DTI_Ratio"] ** 2
        out["Credit_Score_sq"] = out["Credit_Score"] ** 2
        out = out.drop(columns=["DTI_Ratio", "Credit_Score"])
        return out[ENGINEERED_NUMERIC_COLS + ORDINAL_COLS + ONEHOT_COLS]

    return out[BASE_NUMERIC_COLS + ORDINAL_COLS + ONEHOT_COLS]


def _build_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    """Build a leak-free preprocessing pipeline matching the notebook."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )
    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["Graduate", "Not Graduate"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    onehot_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("ord", ordinal_pipe, ORDINAL_COLS),
            ("ohe", onehot_pipe, ONEHOT_COLS),
        ],
        remainder="drop",
    )


def compute_dataset_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute reference statistics for UI defaults, bounds, and comparisons."""
    labeled = df.dropna(subset=[TARGET_COL]).copy()
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in BASE_NUMERIC_COLS:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        numeric_stats[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
        }

    category_options: dict[str, list[str]] = {}
    for col in ORDINAL_COLS + ONEHOT_COLS:
        category_options[col] = sorted(df[col].dropna().astype(str).unique().tolist())

    approval_counts = labeled[TARGET_COL].value_counts().to_dict()
    total_labeled = len(labeled)
    approval_rate = (
        float(approval_counts.get("Yes", 0) / total_labeled) if total_labeled else 0.0
    )

    return {
        "total_rows": int(len(df)),
        "labeled_rows": int(total_labeled),
        "missing_target_rows": int(df[TARGET_COL].isna().sum()),
        "total_features": int(len(ALL_FEATURE_COLS)),
        "approval_counts": {k: int(v) for k, v in approval_counts.items()},
        "approval_rate": approval_rate,
        "numeric_stats": numeric_stats,
        "category_options": category_options,
    }


def compute_correlations(df: pd.DataFrame) -> pd.Series:
    """Compute Pearson correlation of encoded numeric features with Loan_Approved."""
    work = df.dropna(subset=[TARGET_COL]).copy()
    if ID_COL in work.columns:
        work = work.drop(columns=[ID_COL])

    y = (work[TARGET_COL].astype(str) == "Yes").astype(int)
    X = work[ALL_FEATURE_COLS].copy()

    for col in BASE_NUMERIC_COLS:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X[col] = X[col].fillna(X[col].mean())

    for col in ORDINAL_COLS + ONEHOT_COLS:
        mode_val = X[col].mode(dropna=True)
        fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
        X[col] = X[col].fillna(fill_val).astype(str)

    X["Education_Level"] = (X["Education_Level"] == "Not Graduate").astype(int)
    encoded = pd.get_dummies(X, columns=ONEHOT_COLS, drop_first=True, dtype=float)
    encoded[TARGET_COL] = y.to_numpy()
    corr = encoded.corr(numeric_only=True)[TARGET_COL].drop(TARGET_COL)
    return corr.sort_values(ascending=False)


def train_all_models(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Train all CreditWise models using leak-free pipelines and return artifacts."""
    df = load_dataset(data_path)
    # Drop rows with missing target labels instead of imputing synthetic outcomes
    labeled = df.dropna(subset=[TARGET_COL]).copy()
    y = (labeled[TARGET_COL].astype(str) == "Yes").astype(int)

    indices = np.arange(len(labeled))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    models: dict[str, Pipeline] = {}
    metrics: dict[str, dict[str, Any]] = {}

    for name, spec in MODEL_SPECS.items():
        engineered = bool(spec["engineered"])
        numeric_cols = ENGINEERED_NUMERIC_COLS if engineered else BASE_NUMERIC_COLS

        X_prepared = prepare_features(labeled, engineered=engineered)
        X_train = X_prepared.iloc[train_idx]
        X_test = X_prepared.iloc[test_idx]

        pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(numeric_cols)),
                ("classifier", spec["estimator"]()),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        models[name] = pipeline
        metrics[name] = {
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "confusion_matrix": cm.tolist(),
            "engineered": engineered,
            "description": spec["description"],
        }

    stats = compute_dataset_stats(df)
    correlations = compute_correlations(df)

    return {
        "models": models,
        "metrics": metrics,
        "stats": stats,
        "correlations": correlations,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
    }


def save_artifacts(artifacts: dict[str, Any], models_dir: Path = MODELS_DIR) -> None:
    """Persist trained model pipelines and evaluation metrics."""
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, models_dir / ARTIFACTS_PATH.name)
    metrics_payload = {
        "train_size": artifacts["train_size"],
        "test_size": artifacts["test_size"],
        "stats": {
            "total_rows": artifacts["stats"]["total_rows"],
            "labeled_rows": artifacts["stats"]["labeled_rows"],
            "missing_target_rows": artifacts["stats"]["missing_target_rows"],
            "approval_rate": artifacts["stats"]["approval_rate"],
        },
        "metrics": artifacts["metrics"],
    }
    (models_dir / METRICS_PATH.name).write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    trained = train_all_models()
    save_artifacts(trained)
    print(
        f"Trained {len(trained['models'])} models on "
        f"{trained['train_size']} train / {trained['test_size']} test labeled samples."
    )
    print(f"Saved artifacts to {MODELS_DIR}")
    for model_name, m in trained["metrics"].items():
        print(
            f"- {model_name}: "
            f"Precision={m['precision']:.3f}, Recall={m['recall']:.3f}, "
            f"F1={m['f1']:.3f}, Accuracy={m['accuracy']:.3f}, "
            f"CM={m['confusion_matrix']}"
        )
