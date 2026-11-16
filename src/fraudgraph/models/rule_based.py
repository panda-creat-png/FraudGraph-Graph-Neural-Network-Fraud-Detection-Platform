"""Rule-based heuristic fraud detection baseline."""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from fraudgraph.models.base import BaseFraudModel
from fraudgraph.models.evaluate import ModelEvaluator


class RuleBasedBaseline(BaseFraudModel):
    """Transparent heuristic rule engine providing a baseline and explainable rules."""

    def __init__(self, name: str = "RuleEngine_Baseline"):
        super().__init__(model_name=name)
        self.rules_config = {
            "velocity_burst": {"min_count_1h": 4, "min_amount": 200.0, "score": 0.40},
            "device_sharing_nexus": {"min_shared_devices": 3, "score": 0.40},
            "circular_wash_trading": {"score": 0.35},
            "amount_spike": {"min_ratio": 4.0, "min_amount": 500.0, "score": 0.25},
            "high_concentration": {"min_hhi": 0.85, "min_tx_24h": 3, "score": 0.20}
        }

    def evaluate_row_rules(self, row: pd.Series) -> Tuple[float, List[str]]:
        """Evaluate rules on an individual feature row and return (score, triggered_rule_descriptions)."""
        triggered = []
        score = 0.0

        # Helper to extract clean scalar
        def _get_val(k, default=0.0):
            val = row.get(k, default)
            if hasattr(val, "values"):
                arr = val.values
                return float(arr[0]) if len(arr) > 0 else default
            return float(val) if val is not None else default

        # 1. Velocity Burst Rule
        c_1h = _get_val("sender_tx_count_1h", 0)
        amt = _get_val("amount", 0)
        if c_1h >= self.rules_config["velocity_burst"]["min_count_1h"] and amt >= self.rules_config["velocity_burst"]["min_amount"]:
            score += self.rules_config["velocity_burst"]["score"]
            triggered.append(f"Rapid velocity burst: {int(c_1h)} transactions in 1 hour (Amount: ${amt:,.2f})")

        # 2. Shared Device Nexus Rule
        dev_shared = _get_val("sender_device_shared_count", 1)
        if dev_shared >= self.rules_config["device_sharing_nexus"]["min_shared_devices"]:
            score += self.rules_config["device_sharing_nexus"]["score"]
            triggered.append(f"Device sharing nexus: Device used by {int(dev_shared)} distinct accounts")

        # 3. Circular Wash-Trading Cycle Rule
        has_2c = bool(_get_val("has_reciprocal_edge", 0))
        has_3c = bool(_get_val("has_3_cycle", 0))
        if has_2c or has_3c:
            score += self.rules_config["circular_wash_trading"]["score"]
            cycle_type = "3-cycle ($A \\to B \\to C \\to A$)" if has_3c else "2-cycle ($A \\leftrightarrow B$)"
            triggered.append(f"Suspicious cyclic routing detected: {cycle_type}")

        # 4. Unusual Amount Spike Rule
        ratio = _get_val("amount_to_avg_ratio_sender", 1.0)
        if ratio >= self.rules_config["amount_spike"]["min_ratio"] and amt >= self.rules_config["amount_spike"]["min_amount"]:
            score += self.rules_config["amount_spike"]["score"]
            triggered.append(f"Amount spike: Transfer is {ratio:.1f}x higher than sender 7-day average")

        # 5. Counterparty Concentration Rule
        hhi = _get_val("sender_concentration_hhi", 0.0)
        c_24h = _get_val("sender_tx_count_24h", 0)
        if hhi >= self.rules_config["high_concentration"]["min_hhi"] and c_24h >= self.rules_config["high_concentration"]["min_tx_24h"]:
            score += self.rules_config["high_concentration"]["score"]
            triggered.append(f"High counterparty concentration: Outgoing HHI is {hhi:.2f}")

        # Normalized risk score in [0.0, 1.0]
        final_score = min(1.0, score)
        return final_score, triggered

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None
    ) -> "RuleBasedBaseline":
        """Rules are deterministic; tuning threshold exclusively on validation set."""
        self.is_fitted = True
        if X_val is not None and y_val is not None:
            val_probs = self.predict_proba(X_val)
            self.threshold = ModelEvaluator.select_threshold_on_validation(
                y_val_true=y_val,
                y_val_prob=val_probs,
                strategy="f1"
            )
        else:
            self.threshold = 0.40
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Compute composite rule risk score for each row."""
        scores = []
        for _, row in X.iterrows():
            score, _ = self.evaluate_row_rules(row)
            scores.append(score)
        return np.array(scores, dtype=float)

    def explain_row(self, row: pd.Series) -> Dict[str, Any]:
        """Explain an individual row's prediction."""
        score, triggered = self.evaluate_row_rules(row)
        return {
            "model": self.model_name,
            "risk_score": round(score, 4),
            "triggered_rules": triggered,
            "num_triggered": len(triggered),
            "is_flagged": bool(score >= self.threshold)
        }

    def save(self, filepath: str) -> None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({
                "model_name": self.model_name,
                "threshold": self.threshold,
                "rules_config": self.rules_config,
                "metrics": self.metrics
            }, f, indent=2)

    def load(self, filepath: str) -> "RuleBasedBaseline":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.model_name = data["model_name"]
            self.threshold = data["threshold"]
            self.rules_config = data["rules_config"]
            self.metrics = data.get("metrics", {})
            self.is_fitted = True
        return self
