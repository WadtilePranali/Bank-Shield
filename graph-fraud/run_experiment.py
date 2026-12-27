"""One-command runner for Phase 6 Elliptic GNN vs. non-graph temporal comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from loader import DEFAULT_ELLIPTIC_DIR, load_elliptic_data
from models import train_eval_torch_model, train_eval_xgboost
from visualize import extract_suspicious_clusters, render_suspicious_clusters_png

OUTPUTS_DIR = MODULE_DIR / "outputs"


def run_elliptic_benchmark(
    data_dir: Path = DEFAULT_ELLIPTIC_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    epochs: int = 80,
) -> dict[str, Any]:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    data, stats, node_meta_df, clean_edges_df = load_elliptic_data(data_dir=data_dir)

    xgb_metrics, _ = train_eval_xgboost(data)
    mlp_metrics, _ = train_eval_torch_model(data, is_graph=False, epochs=epochs)
    gnn_metrics, gnn_probs = train_eval_torch_model(data, is_graph=True, epochs=epochs)

    cluster_graph, cluster_summaries = extract_suspicious_clusters(
        node_meta_df=node_meta_df,
        edges_df=clean_edges_df,
        gnn_probs=gnn_probs,
    )
    png_path = render_suspicious_clusters_png(
        cluster_graph=cluster_graph,
        summaries=cluster_summaries,
        output_path=outputs_dir / "suspicious_clusters.png",
    )

    report = {
        "dataset": "Elliptic Bitcoin Transaction Graph (separate crypto module)",
        "graph_stats": stats,
        "models": [xgb_metrics, mlp_metrics, gnn_metrics],
        "suspicious_clusters": cluster_summaries,
        "cluster_visualization_png": str(png_path.relative_to(MODULE_DIR.parent)).replace("\\", "/"),
    }
    (outputs_dir / "elliptic_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_elliptic_benchmark(), indent=2))
