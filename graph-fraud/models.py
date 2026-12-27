"""Non-graph baselines (XGBoost, Tabular MLP) vs. PyTorch Geometric GraphSAGE."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

import pyg_compat  # noqa: F401
from torch_geometric.nn import SAGEConv


class TabularMLP(nn.Module):
    """Non-graph neural baseline using node features only (no message passing)."""

    def __init__(self, in_channels: int, hidden_channels: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class GraphSAGEClassifier(nn.Module):
    """2-layer inductive PyTorch Geometric GraphSAGE with residual skip projection."""

    def __init__(self, in_channels: int, hidden_channels: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.skip = nn.Linear(in_channels, hidden_channels)
        self.head = nn.Linear(hidden_channels, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = self.bn1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.conv2(h, edge_index)
        h = self.bn2(h)
        h = F.relu(h + self.skip(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h).squeeze(-1)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    preds = (y_prob >= threshold).astype(np.int64)
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "illicit_f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "illicit_precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "illicit_recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "threshold": round(float(threshold), 4),
    }


def _best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.2, 0.9, 15):
        f1 = f1_score(y_val, (p_val >= th).astype(np.int64), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


def train_eval_xgboost(data) -> tuple[dict[str, Any], np.ndarray]:
    x_np = data.x.numpy()
    y_np = data.y.numpy()
    tr, va, te = data.train_mask.numpy(), data.val_mask.numpy(), data.test_mask.numpy()

    neg_count = float(np.sum(y_np[tr] == 0))
    pos_count = max(float(np.sum(y_np[tr] == 1)), 1.0)

    t0 = time.perf_counter()
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg_count / pos_count,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(x_np[tr], y_np[tr], eval_set=[(x_np[va], y_np[va])], verbose=False)
    train_s = round(time.perf_counter() - t0, 2)

    p_val = clf.predict_proba(x_np[va])[:, 1]
    th = _best_f1_threshold(y_np[va], p_val)
    p_test = clf.predict_proba(x_np[te])[:, 1]
    metrics = compute_binary_metrics(y_np[te], p_test, threshold=th)
    metrics.update({"model": "XGBoost (non-graph baseline)", "train_seconds": train_s})
    return metrics, clf.predict_proba(x_np)[:, 1]


def train_eval_torch_model(
    data,
    is_graph: bool,
    epochs: int = 80,
    lr: float = 0.005,
    hidden_channels: int = 128,
) -> tuple[dict[str, Any], np.ndarray]:
    torch.manual_seed(42)
    y_float = data.y.float()
    tr, va, te = data.train_mask, data.val_mask, data.test_mask

    pos = max(float((data.y[tr] == 1).sum()), 1.0)
    neg = float((data.y[tr] == 0).sum())
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)

    model: nn.Module = (
        GraphSAGEClassifier(data.num_node_features, hidden_channels=hidden_channels)
        if is_graph
        else TabularMLP(data.num_node_features, hidden_channels=hidden_channels)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_pr = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index) if is_graph else model(data.x)
        loss = criterion(logits[tr], y_float[tr])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(data.x, data.edge_index) if is_graph else model(data.x)
            p_val = torch.sigmoid(val_logits[va]).numpy()
            val_pr = float(average_precision_score(data.y[va].numpy(), p_val))
            if val_pr > best_val_pr:
                best_val_pr = val_pr
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    train_s = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        all_logits = model(data.x, data.edge_index) if is_graph else model(data.x)
        all_probs = torch.sigmoid(all_logits).numpy()

    th = _best_f1_threshold(data.y[va].numpy(), all_probs[va.numpy()])
    metrics = compute_binary_metrics(data.y[te].numpy(), all_probs[te.numpy()], threshold=th)
    metrics.update({
        "model": "PyG GraphSAGE (2-layer SAGEConv)" if is_graph else "TabularMLP (non-graph baseline)",
        "train_seconds": train_s,
        "best_val_epoch": best_epoch,
        "best_val_pr_auc": round(best_val_pr, 4),
    })
    return metrics, all_probs
