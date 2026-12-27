"""Unit & smoke tests for standalone Phase 6 Elliptic GNN & NetworkX module."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GRAPH_DIR = Path(__file__).resolve().parents[1]
if str(GRAPH_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_DIR))

from loader import load_elliptic_data
from models import train_eval_torch_model, train_eval_xgboost
from visualize import extract_suspicious_clusters, render_suspicious_clusters_png


def _build_synthetic_elliptic(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    n_nodes = 120
    tx_ids = np.arange(1000, 1000 + n_nodes)
    steps = np.repeat(np.arange(1, 41), 3)[:n_nodes]
    feats = rng.normal(0.0, 1.0, size=(n_nodes, 165)).astype(np.float32)

    classes = []
    for i in range(n_nodes):
        if i % 5 == 0:
            classes.append("unknown")
        elif i % 4 == 0:
            classes.append("1")
            feats[i, :5] += 2.2
        else:
            classes.append("2")

    pd.DataFrame({"txId": tx_ids, "class": classes}).to_csv(tmp_path / "elliptic_txs_classes.csv", index=False)

    edges = []
    for step in range(1, 41):
        base = (step - 1) * 3
        if base + 2 < n_nodes:
            edges.append((tx_ids[base], tx_ids[base + 1]))
            edges.append((tx_ids[base + 1], tx_ids[base + 2]))
    pd.DataFrame(edges, columns=["txId1", "txId2"]).to_csv(tmp_path / "elliptic_txs_edgelist.csv", index=False)

    feat_mat = np.column_stack([tx_ids, steps, feats])
    pd.DataFrame(feat_mat).to_csv(tmp_path / "elliptic_txs_features.csv", header=False, index=False)
    return tmp_path


def test_loader_temporal_splits_and_models(tmp_path):
    synth_dir = _build_synthetic_elliptic(tmp_path)
    data, stats, node_meta_df, clean_edges_df = load_elliptic_data(
        data_dir=synth_dir, train_end_step=25, val_end_step=31
    )
    assert stats["num_nodes"] == 120
    assert stats["cross_step_edges"] == 0
    assert not (data.train_mask & data.test_mask).any()
    assert not (data.val_mask & data.test_mask).any()

    xgb_res, _ = train_eval_xgboost(data)
    mlp_res, _ = train_eval_torch_model(data, is_graph=False, epochs=6)
    gnn_res, gnn_probs = train_eval_torch_model(data, is_graph=True, epochs=6)
    for res in (xgb_res, mlp_res, gnn_res):
        assert 0.0 <= res["pr_auc"] <= 1.0
        assert 0.0 <= res["illicit_f1"] <= 1.0

    cluster_graph, summaries = extract_suspicious_clusters(
        node_meta_df=node_meta_df,
        edges_df=clean_edges_df,
        gnn_probs=gnn_probs,
        min_time_step=32,
        top_k_clusters=2,
        prob_threshold=0.5,
    )
    out_png = render_suspicious_clusters_png(cluster_graph, summaries, tmp_path / "clusters.png")
    assert out_png.exists()
    assert out_png.stat().st_size > 1000


def test_real_elliptic_results_schema_if_generated():
    results_file = GRAPH_DIR / "outputs" / "elliptic_results.json"
    if results_file.exists():
        report = json.loads(results_file.read_text(encoding="utf-8"))
        assert len(report["models"]) == 3
        assert report["graph_stats"]["num_nodes"] == 203769
