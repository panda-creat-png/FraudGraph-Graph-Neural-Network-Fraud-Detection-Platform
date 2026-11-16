"""Data ingestion and storage interface for FraudGraph."""

import logging
from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
from sqlalchemy.orm import Session
from fraudgraph.config import settings
from fraudgraph.data.generator import SyntheticDataGenerator
from fraudgraph.db.models import Account, Transaction, Base
from fraudgraph.db.session import engine, SessionLocal, init_db

logger = logging.getLogger(__name__)


class DataLoader:
    """Manages raw/processed dataset loading, synthetic generation, and database sync."""

    def __init__(self, raw_dir: Optional[Path] = None, processed_dir: Optional[Path] = None):
        self.raw_dir = raw_dir or (Path(__file__).resolve().parent.parent.parent.parent / "data" / "raw")
        self.processed_dir = processed_dir or (Path(__file__).resolve().parent.parent.parent.parent / "data" / "processed")
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_or_generate_synthetic(
        self,
        num_accounts: int = 250,
        num_transactions: int = 3500,
        fraud_ratio: float = 0.05,
        force_regenerate: bool = False,
        seed: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load cached synthetic dataset if available; otherwise generate, cache, and return."""
        acc_file = self.processed_dir / "accounts.csv"
        tx_file = self.processed_dir / "transactions.csv"

        if not force_regenerate and acc_file.exists() and tx_file.exists():
            logger.info("Loading cached synthetic dataset from %s", self.processed_dir)
            accounts_df = pd.read_csv(acc_file, parse_dates=["created_at"])
            transactions_df = pd.read_csv(tx_file, parse_dates=["timestamp"])
            return accounts_df, transactions_df

        logger.info("Generating fresh synthetic dataset (seed=%d)...", seed)
        gen = SyntheticDataGenerator(
            num_accounts=num_accounts,
            num_transactions=num_transactions,
            fraud_ratio=fraud_ratio,
            seed=seed
        )
        accounts_df, transactions_df = gen.generate()

        accounts_df.to_csv(acc_file, index=False)
        transactions_df.to_csv(tx_file, index=False)
        logger.info("Saved synthetic dataset to %s (%d accounts, %d transactions)",
                    self.processed_dir, len(accounts_df), len(transactions_df))

        return accounts_df, transactions_df

    def sync_to_db(self, accounts_df: pd.DataFrame, transactions_df: pd.DataFrame, db: Optional[Session] = None):
        """Populate relational database tables with accounts and transactions."""
        init_db()
        should_close = False
        if db is None:
            db = SessionLocal()
            should_close = True

        try:
            # Sync Accounts
            existing_acc_ids = set(row[0] for row in db.query(Account.account_id).all())
            new_accounts = []
            for _, row in accounts_df.iterrows():
                if row["account_id"] not in existing_acc_ids:
                    new_accounts.append(Account(
                        account_id=str(row["account_id"]),
                        account_type=str(row.get("account_type", "consumer")),
                        created_at=pd.to_datetime(row["created_at"]).to_pydatetime(),
                        initial_risk_score=float(row.get("initial_risk_score", 0.0)),
                        is_compromised=bool(row.get("is_compromised", False))
                    ))
            if new_accounts:
                db.bulk_save_objects(new_accounts)
                db.commit()

            # Sync Transactions
            existing_tx_ids = set(row[0] for row in db.query(Transaction.transaction_id).all())
            new_transactions = []
            for _, row in transactions_df.iterrows():
                if row["transaction_id"] not in existing_tx_ids:
                    new_transactions.append(Transaction(
                        transaction_id=str(row["transaction_id"]),
                        sender_id=str(row["sender_id"]),
                        receiver_id=str(row["receiver_id"]),
                        timestamp=pd.to_datetime(row["timestamp"]).to_pydatetime(),
                        amount=float(row["amount"]),
                        currency=str(row.get("currency", "USD")),
                        channel=str(row.get("channel", "mobile")),
                        device_id=str(row["device_id"]) if pd.notna(row.get("device_id")) else None,
                        ip_address=str(row["ip_address"]) if pd.notna(row.get("ip_address")) else None,
                        merchant_category=str(row["merchant_category"]) if pd.notna(row.get("merchant_category")) else None,
                        synthetic_is_fraud=int(row.get("synthetic_is_fraud", 0)),
                        synthetic_pattern=str(row.get("synthetic_pattern", "normal"))
                    ))
            if new_transactions:
                db.bulk_save_objects(new_transactions)
                db.commit()

            logger.info("Database synchronized: %d accounts, %d transactions",
                        len(new_accounts), len(new_transactions))
        finally:
            if should_close:
                db.close()

    def load_public_dataset_adapter(self, filepath: Path, source_format: str = "paysim") -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Adapter mapping documented public fraud datasets (e.g. PaySim) to FraudGraph schema."""
        if not filepath.exists():
            raise FileNotFoundError(f"Public dataset file not found: {filepath}")

        df = pd.read_csv(filepath)
        if source_format.lower() == "paysim":
            # Map PaySim columns: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud
            import datetime
            base_time = datetime.datetime(2026, 1, 1, 0, 0, 0)
            df["timestamp"] = df["step"].apply(lambda s: base_time + datetime.timedelta(hours=int(s)))
            df["transaction_id"] = [f"PAYSIM_{i:07d}" for i in range(len(df))]
            df["sender_id"] = df["nameOrig"]
            df["receiver_id"] = df["nameDest"]
            df["synthetic_is_fraud"] = df["isFraud"].astype(int)
            df["synthetic_pattern"] = df["isFraud"].apply(lambda x: "paysim_fraud" if x == 1 else "normal")
            df["channel"] = df["type"].str.lower()
            df["device_id"] = None
            df["ip_address"] = None
            df["merchant_category"] = df["type"]

            unique_accounts = pd.unique(df[["sender_id", "receiver_id"]].values.ravel())
            accounts_df = pd.DataFrame({
                "account_id": unique_accounts,
                "account_type": ["merchant" if str(a).startswith("M") else "consumer" for a in unique_accounts],
                "created_at": base_time - datetime.timedelta(days=30),
                "initial_risk_score": 0.0,
                "is_compromised": False
            })

            transactions_df = df[[
                "transaction_id", "sender_id", "receiver_id", "timestamp",
                "amount", "channel", "device_id", "ip_address", "merchant_category",
                "synthetic_is_fraud", "synthetic_pattern"
            ]].copy()
            transactions_df["currency"] = "USD"
            return accounts_df, transactions_df
        else:
            raise ValueError(f"Unsupported public dataset format: {source_format}")
