"""Elliptic Bitcoin transaction graph loader with strict temporal train/val/test splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import pyg_compat  # noqa: F401 - must run before importing torch_geometric
from torch_geometric.data import Data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ELLIPTIC_DIR = PROJECT_ROOT / "data" / "raw" / "elliptic"


def load_elliptic_data(
    data_dir: Path = DEFAULT_ELLIPTIC_DIR,
    train_end_step: int = 31,
    val_end_step: int = 34,
) -> tuple[Data, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load Elliptic CSVs into a PyG Data object with chronological split masks.

    Labels:
        class == '1' -> 1 (illicit)
        class == '2' -> 0 (licit)
        class == 'unknown' -> -1 (unlabeled, excluded from supervised loss/eval)
    """
    classes_path = data_dir / "elliptic_txs_classes.csv"
    edges_path = data_dir / "elliptic_txs_edgelist.csv"
    features_path = data_dir / "elliptic_txs_features.csv"

    for p in (classes_path, edges_path, features_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing Elliptic dataset file: {p}")

    classes_df = pd.read_csv(classes_path)
    edges_df = pd.read_csv(edges_path)
    features_df = pd.read_csv(features_path, header=None)

    tx_ids = features_df.iloc[:, 0].astype(np.int64).to_numpy()
    time_steps = features_df.iloc[:, 1].astype(np.int64).to_numpy()
    x_np = features_df.iloc[:, 2:].astype(np.float32).to_numpy()

    tx_to_idx = {int(tx): i for i, tx in enumerate(tx_ids)}

    label_map = {"1": 1, "2": 0, "unknown": -1}
    class_lookup = dict(zip(classes_df["txId"].astype(np.int64), classes_df["class"].astype(str)))
    y_np = np.array([label_map.get(class_lookup.get(int(tx), "unknown"), -1) for tx in tx_ids], dtype=np.int64)

    # Vectorized edge mapping; drop any edge whose endpoints are absent from features table.
    src_idx = edges_df["txId1"].astype(np.int64).map(tx_to_idx)
    dst_idx = edges_df["txId2"].astype(np.int64).map(tx_to_idx)
    valid_edges = src_idx.notna() & dst_idx.notna()
    src_arr = src_idx[valid_edges].astype(np.int64).to_numpy()
    dst_arr = dst_idx[valid_edges].astype(np.int64).to_numpy()

    cross_step_edges = int(np.sum(time_steps[src_arr] != time_steps[dst_arr]))

    # GraphSAGE aggregates neighborhood signals symmetrically when directed flows are complemented
    # or can keep directed edges; adding reverse edges lets information flow both upstream and downstream.
    edge_index_dir = np.vstack([src_arr, dst_arr])
    edge_index_undir = np.hstack([edge_index_dir, np.vstack([dst_arr, src_arr])])

    labeled = y_np >= 0
    train_mask = labeled & (time_steps <= train_end_step)
    val_mask = labeled & (time_steps > train_end_step) & (time_steps <= val_end_step)
    test_mask = labeled & (time_steps > val_end_step)

    # Standardize features strictly using training-window statistics to avoid temporal scaling leakage.
    train_all_mask = time_steps <= train_end_step
    mean = x_np[train_all_mask].mean(axis=0, keepdims=True)
    std = np.where(x_np[train_all_mask].std(axis=0, keepdims=True) < 1e-6, 1.0, x_np[train_all_mask].std(axis=0, keepdims=True))
    x_norm = ((x_np - mean) / std).astype(np.float32)

    data = Data(
        x=torch.from_numpy(x_norm),
        edge_index=torch.from_numpy(edge_index_undir).long(),
        y=torch.from_numpy(y_np).long(),
        time_step=torch.from_numpy(time_steps).long(),
        tx_id=torch.from_numpy(tx_ids).long(),
        train_mask=torch.from_numpy(train_mask),
        val_mask=torch.from_numpy(val_mask),
        test_mask=torch.from_numpy(test_mask),
    )

    stats = {
        "num_nodes": int(len(tx_ids)),
        "num_directed_edges": int(len(src_arr)),
        "num_message_passing_edges": int(edge_index_undir.shape[1]),
        "num_features": int(x_np.shape[1]),
        "num_illicit_total": int(np.sum(y_np == 1)),
        "num_licit_total": int(np.sum(y_np == 0)),
        "num_unknown_total": int(np.sum(y_np == -1)),
        "cross_step_edges": cross_step_edges,
        "splits": {
            "train_steps": f"1..{train_end_step}",
            "train_labeled": int(np.sum(train_mask)),
            "train_illicit": int(np.sum(y_np[train_mask] == 1)),
            "val_steps": f"{train_end_step + 1}..{val_end_step}",
            "val_labeled": int(np.sum(val_mask)),
            "val_illicit": int(np.sum(y_np[val_mask] == 1)),
            "test_steps": f"{val_end_step + 1}..{int(time_steps.max())}",
            "test_labeled": int(np.sum(test_mask)),
            "test_illicit": int(np.sum(y_np[test_mask] == 1)),
        },
    }

    node_meta_df = pd.DataFrame({
        "node_idx": np.arange(len(tx_ids), dtype=np.int64),
        "txId": tx_ids,
        "time_step": time_steps,
        "label": y_np,
    })
    clean_edges_df = pd.DataFrame({"src_idx": src_arr, "dst_idx": dst_arr})
    return data, stats, node_meta_df, clean_edges_df
