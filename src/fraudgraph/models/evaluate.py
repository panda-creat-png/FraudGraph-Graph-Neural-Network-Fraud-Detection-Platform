"""Evaluation metrics, validation-only threshold tuning, and review-capacity benchmark."""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


class ModelEvaluator:
    """Computes comprehensive fraud detection metrics, emphasizing imbalanced classification."""

    @staticmethod
    def evaluate_predictions(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        threshold: float = 0.5,
        review_capacity_percent: float = 0.05
    ) -> Dict[str, Any]:
        """Compute precision, recall, PR-AUC, ROC-AUC, FPR, and Precision@Capacity."""
        y_true = np.asarray(y_true, dtype=int)
        y_prob = np.asarray(y_prob, dtype=float)
        y_pred = (y_prob >= threshold).astype(int)

        # Basic confusion matrix metrics
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        # Area under curve metrics
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            roc_auc = 0.5

        try:
            pr_auc = float(average_precision_score(y_true, y_prob))
        except ValueError:
            pr_auc = 0.0

        # Precision @ Top Review Capacity (e.g. top 5% of highest-risk transactions reviewed)
        n_samples = len(y_true)
        k_capacity = max(1, int(n_samples * review_capacity_percent))
        sorted_indices = np.argsort(-y_prob)
        top_k_indices = sorted_indices[:k_capacity]
        top_k_true = y_true[top_k_indices]
        precision_at_capacity = float(np.mean(top_k_true))
        recall_at_capacity = float(np.sum(top_k_true) / max(1, np.sum(y_true)))

        return {
            "threshold": round(float(threshold), 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "fpr": round(fpr, 4),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "review_capacity_percent": review_capacity_percent,
            "precision_at_capacity": round(precision_at_capacity, 4),
            "recall_at_capacity": round(recall_at_capacity, 4)
        }

    @staticmethod
    def select_threshold_on_validation(
        y_val_true: np.ndarray,
        y_val_prob: np.ndarray,
        strategy: str = "f1",
        target_capacity: float = 0.05
    ) -> float:
        """Choose classification threshold using the VALIDATION SET ONLY to prevent test leakage.

        Strategies:
        - 'f1': maximizes F1 score on validation set
        - 'capacity': chooses threshold corresponding to top review capacity percent
        """
        y_val_true = np.asarray(y_val_true, dtype=int)
        y_val_prob = np.asarray(y_val_prob, dtype=float)

        if strategy == "capacity":
            # Threshold at (1 - target_capacity) quantile of validation probabilities
            cutoff = float(np.percentile(y_val_prob, (1.0 - target_capacity) * 100.0))
            return max(0.01, min(0.99, cutoff))

        # Default strategy: search best F1 on candidate thresholds
        candidate_thresholds = np.linspace(0.05, 0.95, 91)
        best_threshold = 0.5
        best_score = -1.0

        for thresh in candidate_thresholds:
            preds = (y_val_prob >= thresh).astype(int)
            score = f1_score(y_val_true, preds, zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = float(thresh)

        return round(best_threshold, 4)
