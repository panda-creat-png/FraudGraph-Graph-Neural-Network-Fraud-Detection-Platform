"""Compare frozen weights on the local holdout and three fresh synthetic streams."""

import json

import pandas as pd

from fraudgraph.config import settings, PROJECT_ROOT
from fraudgraph.data.generator import SyntheticDataGenerator
from fraudgraph.features.extractor import FeatureExtractor
from fraudgraph.models.evaluate import ModelEvaluator
from fraudgraph.models.gnn import GraphSAGEModel
from fraudgraph.models.tabular import TabularBaselineModel


def benchmark():
    root = PROJECT_ROOT / "data" / "processed"
    models = {
        "gnn": GraphSAGEModel().load(str(root / "models" / "gnn")),
        "tabular": TabularBaselineModel().load(str(root / "models" / "tabular.joblib")),
    }
    if models["gnn"].model is None:
        raise RuntimeError("The benchmark requires PyTorch and trained GraphSAGE weights.")
    results = {}
    for seed in (None, 101, 202, 303):
        if seed is None:
            df = pd.read_csv(root / "transactions.csv", parse_dates=["timestamp"])
        else:
            _, df = SyntheticDataGenerator(seed=seed).generate()
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        x = FeatureExtractor().extract_batch_incremental(df)
        x[["sender_id", "receiver_id"]] = df[["sender_id", "receiver_id"]]
        n = len(df)
        train_end = int(n * (1 - settings.VAL_SIZE - settings.TEST_SIZE))
        val_end = train_end + int(n * settings.VAL_SIZE)
        splits = {"validation": slice(train_end, val_end), "test": slice(val_end, None)}
        if seed is not None:
            splits = {f"seed_{seed}": slice(None)}
        for name, indices in splits.items():
            y = df["synthetic_is_fraud"].iloc[indices].to_numpy()
            results[name] = {
                key: ModelEvaluator.evaluate_predictions(
                    y, model.predict_proba(x.iloc[indices]), model.threshold,
                    settings.REVIEW_CAPACITY_PERCENT,
                )
                for key, model in models.items()
            }
    return results


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
