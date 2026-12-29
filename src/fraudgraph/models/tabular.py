"""Tabular machine learning models (HistGradientBoosting & LogisticRegression) with balanced class weighting."""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from fraudgraph.models.base import BaseFraudModel
from fraudgraph.models.evaluate import ModelEvaluator
from fraudgraph.features.definitions import FEATURE_NAMES


class TabularBaselineModel(BaseFraudModel):
    """Tabular ML model with class weighting and top feature contribution extraction."""

    def __init__(
        self,
        model_type: str = "hist_gradient_boosting",
        random_state: int = 42
    ):
        name = f"Tabular_{model_type.title()}"
        super().__init__(model_name=name)
        self.model_type = model_type.lower()
        self.random_state = random_state
        self.feature_names = FEATURE_NAMES
        self.scaler = StandardScaler()

        if self.model_type == "logistic_regression":
            self.model = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=self.random_state
            )
        else:  # default: hist_gradient_boosting
            self.model = HistGradientBoostingClassifier(
                class_weight="balanced",
                max_iter=100,
                learning_rate=0.08,
                random_state=self.random_state
            )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None
    ) -> "TabularBaselineModel":
        """Fit tabular model on training data and tune threshold on validation set."""
        X_tr = X_train[self.feature_names].fillna(0.0).values
        y_tr = np.asarray(y_train, dtype=int)

        if self.model_type == "logistic_regression":
            X_tr = self.scaler.fit_transform(X_tr)

        self.model.fit(X_tr, y_tr)
        self.is_fitted = True

        # Validation-set threshold selection
        if X_val is not None and y_val is not None:
            val_probs = self.predict_proba(X_val)
            self.threshold = ModelEvaluator.select_threshold_on_validation(
                y_val_true=y_val,
                y_val_prob=val_probs,
                strategy="f1"
            )
        else:
            self.threshold = 0.50

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict a model risk score between zero and one."""
        X_mat = X[self.feature_names].fillna(0.0).values
        if self.model_type == "logistic_regression":
            X_mat = self.scaler.transform(X_mat)

        probs = self.model.predict_proba(X_mat)[:, 1]
        return np.asarray(probs, dtype=float)

    def explain_row(self, row: pd.Series, top_k: int = 5) -> Dict[str, Any]:
        """Generate local feature attribution explaining why this transaction was scored as risky."""
        row_df = pd.DataFrame([row])[self.feature_names].fillna(0.0)
        prob = float(self.predict_proba(row_df)[0])

        feature_contributions = []

        if self.model_type == "logistic_regression":
            scaled_vals = self.scaler.transform(row_df.values)[0]
            coefs = self.model.coef_[0]
            # Contribution = coef * standardized_value
            for f_name, coef, val, raw_val in zip(self.feature_names, coefs, scaled_vals, row_df.values[0]):
                contrib = float(coef * val)
                feature_contributions.append({
                    "feature": f_name,
                    "value": round(float(raw_val), 3),
                    "contribution": round(contrib, 4)
                })
        else:
            # Local score drops relative to an absent signal. Perturb the
            # amount and its log together. These effects are not additive.
            values = row_df.to_numpy(dtype=float)[0]
            probes = np.tile(values, (len(values), 1))
            np.fill_diagonal(probes, 0.0)
            probes[self.feature_names.index("amount"), self.feature_names.index("log_amount")] = 0
            for name in ("sender_device_shared_count", "sender_ip_shared_count"):
                i = self.feature_names.index(name)
                probes[i, i] = 1.0
            drops = prob - self.model.predict_proba(probes)[:, 1]
            for name, value, drop in zip(self.feature_names, values, drops):
                if name != "log_amount":
                    feature_contributions.append({
                        "feature": name, "value": round(float(value), 3),
                        "contribution": round(float(drop), 6),
                    })

        # Sort by highest positive contribution (risk pushers)
        feature_contributions.sort(key=lambda x: -x["contribution"])
        top_risk_drivers = [fc for fc in feature_contributions if fc["contribution"] > 0][:top_k]

        return {
            "model": self.model_name,
            "risk_score": round(prob, 4),
            "threshold": self.threshold,
            "is_flagged": bool(prob >= self.threshold),
            "top_drivers": top_risk_drivers,
            "all_contributions": feature_contributions
        }

    def save(self, filepath: str) -> None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model_name": self.model_name,
            "model_type": self.model_type,
            "model": self.model,
            "scaler": self.scaler,
            "threshold": self.threshold,
            "feature_names": self.feature_names,
            "metrics": self.metrics,
            "is_fitted": self.is_fitted
        }, filepath)

    def load(self, filepath: str) -> "TabularBaselineModel":
        data = joblib.load(filepath)
        self.model_name = data["model_name"]
        self.model_type = data["model_type"]
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.threshold = data["threshold"]
        self.feature_names = data["feature_names"]
        self.metrics = data.get("metrics", {})
        self.is_fitted = data["is_fitted"]
        return self
