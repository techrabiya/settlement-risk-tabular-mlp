from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_settlement_dataset(n_rows: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    merchants = [f"M_{i:03d}" for i in range(1, 41)]
    hubs = ["Mumbai", "Pune", "Delhi", "Bengaluru", "Chennai"]
    merchant_risk = {m: float(rng.uniform(0.05, 0.35)) for m in merchants}
    hub_risk = {
        "Mumbai": 0.03,
        "Pune": 0.00,
        "Delhi": 0.05,
        "Bengaluru": -0.02,
        "Chennai": 0.01,
    }

    start_date = pd.Timestamp("2026-01-01")
    day_offsets = np.sort(rng.integers(0, 240, size=n_rows))
    settlement_dates = [start_date + pd.Timedelta(days=int(d)) for d in day_offsets]

    rows = []
    for i in range(n_rows):
        m_id = str(rng.choice(merchants))
        hub = str(rng.choice(hubs))
        invoice_amt = float(np.round(rng.lognormal(mean=9.4, sigma=0.7), 2))
        expected_days = int(rng.choice([2, 3, 4, 5], p=[0.25, 0.40, 0.25, 0.10]))
        disputes = int(rng.binomial(n=2, p=min(0.45, merchant_risk[m_id] * 0.8)))

        prob = np.clip(
            merchant_risk[m_id] * 0.55 + hub_risk[hub] + 0.06 * disputes - 0.04,
            0.03,
            0.65,
        )
        is_breach = int(rng.binomial(n=1, p=prob))

        if is_breach == 1:
            actual_days = expected_days + int(rng.integers(1, 6))
            status = str(
                rng.choice(
                    ["SETTLED", "HELD", "CHARGEBACK", "REVERSED"],
                    p=[0.50, 0.25, 0.15, 0.10],
                )
            )
        else:
            actual_days = max(1, expected_days - int(rng.integers(0, 2)))
            status = "SETTLED"

        if status in {"CHARGEBACK", "REVERSED"}:
            drift_loss = float(np.round(invoice_amt * rng.uniform(0.5, 1.0), 2))
        elif status == "HELD":
            drift_loss = float(np.round(invoice_amt * 0.15, 2))
        elif actual_days > expected_days:
            drift_loss = float(
                np.round(invoice_amt * 0.04 * (actual_days - expected_days), 2)
            )
        else:
            drift_loss = 0.0

        rows.append(
            {
                "txn_id": f"TXN_{i:05d}",
                "merchant_id": m_id,
                "hub_city": hub,
                "status": status,
                "invoice_amt": invoice_amt,
                "expected_days": expected_days,
                "actual_days": actual_days,
                "disputes": disputes,
                "settlement_date": settlement_dates[i].strftime("%Y-%m-%d"),
                "drift_loss": drift_loss,
                "is_breach": is_breach,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["settlement_date", "txn_id"]).reset_index(drop=True)
    return df


def strict_time_split(
    df: pd.DataFrame, train_frac: float = 0.80
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values(["settlement_date", "txn_id"]).reset_index(drop=True)
    split_idx = int(len(ordered) * train_frac)
    train_df = ordered.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = ordered.iloc[split_idx:].copy().reset_index(drop=True)

    forbidden_overlap = set(train_df["settlement_date"]).intersection(
        set(test_df["settlement_date"])
    )
    if forbidden_overlap:
        boundary = min(forbidden_overlap)
        train_df = ordered[ordered["settlement_date"] < boundary].copy().reset_index(drop=True)
        test_df = ordered[ordered["settlement_date"] >= boundary].copy().reset_index(drop=True)

    return train_df, test_df


def add_historical_breach_rate(
    train_df: pd.DataFrame, test_df: pd.DataFrame, smoothing: float = 10.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    global_rate = float(train_df["is_breach"].mean())
    stats = (
        train_df.groupby("merchant_id")["is_breach"]
        .agg(["count", "mean"])
        .reset_index()
    )
    stats["hist_merchant_breach_rate"] = (
        stats["count"] * stats["mean"] + smoothing * global_rate
    ) / (stats["count"] + smoothing)

    rate_map = dict(
        zip(stats["merchant_id"], stats["hist_merchant_breach_rate"])
    )

    tr = train_df.copy()
    te = test_df.copy()
    tr["hist_merchant_breach_rate"] = tr["merchant_id"].map(rate_map).fillna(global_rate)
    te["hist_merchant_breach_rate"] = te["merchant_id"].map(rate_map).fillna(global_rate)
    return tr, te


def encode_categoricals_safe(
    train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    vocab_sizes: dict[str, int] = {}
    tr_parts = []
    te_parts = []

    for col in cols:
        uniq = sorted(train_df[col].astype(str).unique().tolist())
        mapping = {val: idx + 1 for idx, val in enumerate(uniq)}
        unk_idx = 0
        vocab_sizes[col] = len(uniq) + 1

        tr_idx = train_df[col].astype(str).map(lambda v: mapping.get(v, unk_idx)).to_numpy()
        te_idx = test_df[col].astype(str).map(lambda v: mapping.get(v, unk_idx)).to_numpy()
        tr_parts.append(tr_idx.reshape(-1, 1))
        te_parts.append(te_idx.reshape(-1, 1))

    return np.hstack(tr_parts), np.hstack(te_parts), vocab_sizes


class TabularMLP(nn.Module):
    def __init__(
        self,
        num_features: int,
        hub_vocab: int,
        merchant_vocab: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        hub_dim = min(16, max(4, (hub_vocab + 1) // 2))
        merch_dim = min(24, max(6, (merchant_vocab + 1) // 3))

        self.hub_emb = nn.Embedding(hub_vocab, hub_dim)
        self.merch_emb = nn.Embedding(merchant_vocab, merch_dim)

        in_dim = num_features + hub_dim + merch_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x_num: torch.Tensor,
        hub_idx: torch.Tensor,
        merch_idx: torch.Tensor,
    ) -> torch.Tensor:
        h = self.hub_emb(hub_idx)
        m = self.merch_emb(merch_idx)
        x = torch.cat([x_num, h, m], dim=1)
        return self.net(x).squeeze(1)


def evaluate_probs(
    y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5
) -> dict[str, object]:
    preds = (probs >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
    }


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_df = build_settlement_dataset(n_rows=4000, seed=42)
    breach_rate = float(raw_df["is_breach"].mean())
    print(f"Dataset shape: {raw_df.shape}, breach rate: {breach_rate:.2%}")

    train_df, test_df = strict_time_split(raw_df, train_frac=0.80)
    train_df, test_df = add_historical_breach_rate(train_df, test_df, smoothing=10.0)

    leakage_cols = {"drift_loss", "status", "actual_days", "txn_id", "settlement_date", "is_breach"}
    numeric_cols = ["invoice_amt", "expected_days", "disputes", "hist_merchant_breach_rate"]
    cat_cols = ["hub_city", "merchant_id"]

    assert leakage_cols.isdisjoint(set(numeric_cols))
    assert leakage_cols.isdisjoint(set(cat_cols))

    y_train = train_df["is_breach"].to_numpy(dtype=np.float32)
    y_test = test_df["is_breach"].to_numpy(dtype=np.float32)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                cat_cols,
            ),
        ]
    )

    X_train_base = preprocessor.fit_transform(train_df[numeric_cols + cat_cols])
    X_test_base = preprocessor.transform(test_df[numeric_cols + cat_cols])

    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train_base, y_train)
    dummy_probs = dummy.predict_proba(X_test_base)[:, 1]
    print("DummyClassifier:", evaluate_probs(y_test.astype(int), dummy_probs))

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
    logreg.fit(X_train_base, y_train)
    logreg_probs = logreg.predict_proba(X_test_base)[:, 1]
    print("LogisticRegression:", evaluate_probs(y_test.astype(int), logreg_probs))

    num_scaler = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_num_train = num_scaler.fit_transform(train_df[numeric_cols]).astype(np.float32)
    X_num_test = num_scaler.transform(test_df[numeric_cols]).astype(np.float32)

    X_cat_train, X_cat_test, vocab_sizes = encode_categoricals_safe(
        train_df, test_df, cat_cols
    )

    train_ds = TensorDataset(
        torch.tensor(X_num_train, dtype=torch.float32),
        torch.tensor(X_cat_train[:, 0], dtype=torch.long),
        torch.tensor(X_cat_train[:, 1], dtype=torch.long),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    model = TabularMLP(
        num_features=len(numeric_cols),
        hub_vocab=vocab_sizes["hub_city"],
        merchant_vocab=vocab_sizes["merchant_id"],
        hidden_dim=64,
        dropout=0.25,
    ).to(device)

    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - pos_count)
    pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 18
    for _ in range(epochs):
        model.train()
        for bx_num, b_hub, b_merch, by in train_loader:
            bx_num = bx_num.to(device)
            b_hub = b_hub.to(device)
            b_merch = b_merch.to(device)
            by = by.to(device)

            optimizer.zero_grad()
            logits = model(bx_num, b_hub, b_merch)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        test_logits = model(
            torch.tensor(X_num_test, dtype=torch.float32, device=device),
            torch.tensor(X_cat_test[:, 0], dtype=torch.long, device=device),
            torch.tensor(X_cat_test[:, 1], dtype=torch.long, device=device),
        )
        mlp_probs = torch.sigmoid(test_logits).cpu().numpy()

    metrics = evaluate_probs(y_test.astype(int), mlp_probs, threshold=0.5)
    print("TabularMLP:", metrics)

    test_eval = test_df.copy()
    test_eval["prob"] = mlp_probs
    test_eval["pred"] = (mlp_probs >= 0.5).astype(int)

    fps = test_eval[(test_eval["pred"] == 1) & (test_eval["is_breach"] == 0)]
    fns = test_eval[(test_eval["pred"] == 0) & (test_eval["is_breach"] == 1)]

    if not fps.empty:
        row = fps.sort_values("prob", ascending=False).iloc[0]
        print(
            f"False Positive -> txn_id={row['txn_id']}, merchant={row['merchant_id']}, "
            f"hub={row['hub_city']}, disputes={row['disputes']}, prob={row['prob']:.3f}: "
            f"उच्च ऐतिहासिक ब्रीच दर या विवादों के कारण मॉडल ने इसे ब्रीच माना, पर वास्तविक सेटलमेंट समय पर हो गया।"
        )

    if not fns.empty:
        row = fns.sort_values("prob", ascending=True).iloc[0]
        print(
            f"False Negative -> txn_id={row['txn_id']}, merchant={row['merchant_id']}, "
            f"hub={row['hub_city']}, disputes={row['disputes']}, prob={row['prob']:.3f}: "
            f"कम विवाद और सामान्य इन्वॉइस होने से मॉडल ने इसे सुरक्षित माना, पर हब/मर्चेंट पर अप्रत्याशित देरी हुई।"
        )


if __name__ == "__main__":
    main()
