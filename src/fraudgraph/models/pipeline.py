"""End-to-end model training, validation-only threshold tuning, and test set benchmark pipeline."""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd

from fraudgraph.config import settings
from fraudgraph.data.loader import DataLoader
from fraudgraph.features.extractor import FeatureExtractor
from fraudgraph.models.rule_based import RuleBasedBaseline
from fraudgraph.models.tabular import TabularBaselineModel
from fraudgraph.models.gnn import GraphSAGEModel
from fraudgraph.models.evaluate import ModelEvaluator
from fraudgraph.db.session import SessionLocal, init_db
from fraudgraph.db.models import ModelRun

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class TrainingPipeline:
    """Orchestrates temporal data splitting, feature engineering, model training, and metrics serialization."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or (Path(__file__).resolve().parent.parent.parent.parent / "data" / "processed")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = self.output_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        num_accounts: int = 250,
        num_transactions: int = 3500,
        fraud_ratio: float = 0.05,
        force_regenerate: bool = False
    ) -> Dict[str, Any]:
        """Execute complete training pipeline and return benchmark summary."""
        init_db()
        loader = DataLoader()

        # 1. Load or Generate Dataset
        logger.info("Loading or generating dataset...")
        accounts_df, transactions_df = loader.load_or_generate_synthetic(
            num_accounts=num_accounts,
            num_transactions=num_transactions,
            fraud_ratio=fraud_ratio,
            force_regenerate=force_regenerate,
            seed=settings.RANDOM_SEED
        )
        # Sync to DB
        loader.sync_to_db(accounts_df, transactions_df)

        # 2. Extract Features Incrementally (Zero Leakage)
        logger.info("Extracting temporal graph features incrementally...")
        extractor = FeatureExtractor()
        transactions_df = transactions_df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        features_df = extractor.extract_batch_incremental(transactions_df)

        # Attach non-duplicate features
        features_to_add = [c for c in features_df.columns if c not in transactions_df.columns]
        full_df = pd.concat([transactions_df, features_df[features_to_add]], axis=1)

        # 3. Time-Based Train / Validation / Test Split
        # Chronological sort guarantees no future lookahead
        full_df = full_df.sort_values(by="timestamp", kind="stable").reset_index(drop=True)
        n = len(full_df)
        n_train = int(n * (1.0 - settings.VAL_SIZE - settings.TEST_SIZE))
        n_val = int(n * settings.VAL_SIZE)

        train_df = full_df.iloc[:n_train].copy()
        val_df = full_df.iloc[n_train:n_train + n_val].copy()
        test_df = full_df.iloc[n_train + n_val:].copy()

        logger.info("Dataset splits: Train=%d, Val=%d, Test=%d (Fraud in Test: %d / %d)",
                    len(train_df), len(val_df), len(test_df),
                    test_df["synthetic_is_fraud"].sum(), len(test_df))

        y_train = train_df["synthetic_is_fraud"].values
        y_val = val_df["synthetic_is_fraud"].values
        y_test = test_df["synthetic_is_fraud"].values

        # 4. Train Models
        results = {}

        # Model 1: Rule-Based Baseline
        logger.info("Training and tuning Rule-Based Baseline...")
        rule_model = RuleBasedBaseline()
        rule_model.fit(X_train=train_df, y_train=y_train, X_val=val_df, y_val=y_val)
        rule_test_probs = rule_model.predict_proba(test_df)
        rule_metrics = ModelEvaluator.evaluate_predictions(
            y_true=y_test,
            y_prob=rule_test_probs,
            threshold=rule_model.threshold,
            review_capacity_percent=settings.REVIEW_CAPACITY_PERCENT
        )
        rule_model.metrics = rule_metrics
        rule_model.save(str(self.models_dir / "rule_based.json"))
        results["rule_based"] = rule_metrics
        logger.info("Rule-Based Test Metrics: PR-AUC=%.4f, ROC-AUC=%.4f, Prec@5%%=%.4f",
                    rule_metrics["pr_auc"], rule_metrics["roc_auc"], rule_metrics["precision_at_capacity"])

        # Model 2: Tabular ML Baseline (HistGradientBoosting)
        logger.info("Training and tuning Tabular HistGradientBoosting Baseline...")
        tabular_model = TabularBaselineModel(model_type="hist_gradient_boosting")
        tabular_model.fit(X_train=train_df, y_train=y_train, X_val=val_df, y_val=y_val)
        tabular_test_probs = tabular_model.predict_proba(test_df)
        tabular_metrics = ModelEvaluator.evaluate_predictions(
            y_true=y_test,
            y_prob=tabular_test_probs,
            threshold=tabular_model.threshold,
            review_capacity_percent=settings.REVIEW_CAPACITY_PERCENT
        )
        tabular_model.metrics = tabular_metrics
        tabular_model.save(str(self.models_dir / "tabular.joblib"))
        results["tabular"] = tabular_metrics
        logger.info("Tabular Test Metrics: PR-AUC=%.4f, ROC-AUC=%.4f, Prec@5%%=%.4f",
                    tabular_metrics["pr_auc"], tabular_metrics["roc_auc"], tabular_metrics["precision_at_capacity"])

        # Model 3: Graph Neural Network (GraphSAGE)
        logger.info("Training and tuning GraphSAGE GNN...")
        gnn_model = GraphSAGEModel(
            hidden_dim=settings.GNN_HIDDEN_DIM,
            epochs=settings.GNN_EPOCHS,
            lr=settings.GNN_LEARNING_RATE
        )
        gnn_model.fit(X_train=train_df, y_train=y_train, X_val=val_df, y_val=y_val)
        gnn_test_probs = gnn_model.predict_proba(test_df)
        gnn_metrics = ModelEvaluator.evaluate_predictions(
            y_true=y_test,
            y_prob=gnn_test_probs,
            threshold=gnn_model.threshold,
            review_capacity_percent=settings.REVIEW_CAPACITY_PERCENT
        )
        gnn_model.metrics = gnn_metrics
        gnn_model.save(str(self.models_dir / "gnn"))
        results["gnn"] = gnn_metrics
        logger.info("GraphSAGE Test Metrics: PR-AUC=%.4f, ROC-AUC=%.4f, Prec@5%%=%.4f",
                    gnn_metrics["pr_auc"], gnn_metrics["roc_auc"], gnn_metrics["precision_at_capacity"])

        # 5. Persist Metrics Summary to disk and database
        summary_path = self.output_dir / "metrics_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        # Save to ModelRun in DB
        db = SessionLocal()
        try:
            db.query(ModelRun).filter_by(is_active=True).update({"is_active": False})
            for m_type, m_metrics in results.items():
                run = ModelRun(
                    run_id=f"RUN_{m_type.upper()}_{int(pd.Timestamp.utcnow().timestamp())}",
                    model_type=m_type,
                    metrics=m_metrics,
                    config={"seed": settings.RANDOM_SEED, "capacity": settings.REVIEW_CAPACITY_PERCENT},
                    threshold=m_metrics["threshold"],
                    is_active=(m_type == settings.ACTIVE_MODEL)
                )
                db.add(run)
            db.commit()
        finally:
            db.close()

        logger.info("Pipeline complete! All models trained and benchmarked.")
        return results


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run()
