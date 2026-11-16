"""Base abstraction for fraud detection models."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd


class BaseFraudModel(ABC):
    """Abstract interface for all FraudGraph models (rule-based, tabular, and GNN)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.threshold: float = 0.5
        self.is_fitted: bool = False
        self.metrics: Dict[str, Any] = {}

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None
    ) -> "BaseFraudModel":
        """Train model parameters."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Output calibrated risk probabilities in [0.0, 1.0]."""
        pass

    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        """Output binary decision using validation-tuned threshold."""
        thresh = threshold if threshold is not None else self.threshold
        probs = self.predict_proba(X)
        return (probs >= thresh).astype(int)

    @abstractmethod
    def save(self, filepath: str) -> None:
        """Persist model artifacts to disk."""
        pass

    @abstractmethod
    def load(self, filepath: str) -> "BaseFraudModel":
        """Load model artifacts from disk."""
        pass
