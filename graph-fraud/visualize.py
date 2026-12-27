"""NetworkX suspicious cluster extraction and matplotlib visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


def extract_suspicious_clusters(
    node_meta_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    gnn_probs: np.ndarray,
    min_time_step: int = 35,
    top_k_clusters: int = 2,
    prob_threshold: float = 0.7,
) -> tuple[nx.DiGraph, list[dict[str, Any]]]:
    """Build directed NetworkX subgraph over the future test window and rank top illicit clusters."""
    test_nodes = node_meta_df[node_meta_df["time_step"] >= min_time_step].copy()
    test_nodes["gnn_prob"] = gnn_probs[test_nodes["node_idx"].to_numpy()]
    node_set = set(test_nodes["node_idx"].tolist())

    sub_edges = edges_df[edges_df["src_idx"].isin(node_set) & edges_df["dst_idx"].isin(node_set)]

    G = nx.DiGraph()
    for row in test_nodes.itertuples(index=False):
        G.add_node(
            int(row.node_idx),
            txId=int(row.txId),
            time_step=int(row.time_step),
            label=int(row.label),
            gnn_prob=float(row.gnn_prob),
        )
    for row in sub_edges.itertuples(index=False):
        G.add_edge(int(row.src_idx), int(row.dst_idx))

    scored_clusters: list[tuple[int, float, set[int]]] = []
    for comp in nx.weakly_connected_components(G):
        if len(comp) < 8 or len(comp) > 60:
            continue
        illicit_cnt = sum(1 for n in comp if G.nodes[n]["label"] == 1)
        high_prob_cnt = sum(1 for n in comp if G.nodes[n]["gnn_prob"] >= prob_threshold)
        if illicit_cnt >= 3 and high_prob_cnt >= 3:
            mean_prob = sum(G.nodes[n]["gnn_prob"] for n in comp) / len(comp)
            scored_clusters.append((illicit_cnt, mean_prob, set(comp)))

    scored_clusters.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = scored_clusters[:top_k_clusters]

    # When connected components span entire time-step snapshots (>180 nodes), extract compact
    # 2-hop ego subgraphs (<=50 nodes) around distinct high-illicit-neighborhood hubs instead.
    if not selected:
        undirected = G.to_undirected()
        illicit_nodes = [n for n in G.nodes() if G.nodes[n]["label"] == 1]
        seed_candidates: list[tuple[int, float, int]] = []
        for seed in illicit_nodes:
            nbrs_1 = set(undirected.neighbors(seed))
            if len(nbrs_1) < 2:
                continue
            illicit_nbrs = sum(1 for v in nbrs_1 if G.nodes[v]["label"] == 1)
            susp_score = sum(G.nodes[v]["gnn_prob"] for v in nbrs_1)
            seed_candidates.append((illicit_nbrs, susp_score, seed))
        seed_candidates.sort(reverse=True)

        used_nodes: set[int] = set()
        for _, _, seed in seed_candidates:
            if seed in used_nodes:
                continue
            ego = nx.ego_graph(undirected, seed, radius=2)
            # Keep bounded to <=45 nodes prioritizing 1-hop neighbors + illicit/high-risk nodes.
            ranked_nodes = sorted(
                ego.nodes(),
                key=lambda v: (
                    v == seed,
                    v in set(undirected.neighbors(seed)),
                    G.nodes[v]["label"] == 1,
                    G.nodes[v]["gnn_prob"],
                ),
                reverse=True,
            )[:45]
            comp_nodes = set(ranked_nodes)
            if len(comp_nodes) < 4:
                continue
            used_nodes.update(comp_nodes)
            illicit_cnt = sum(1 for n in comp_nodes if G.nodes[n]["label"] == 1)
            mean_prob = sum(G.nodes[n]["gnn_prob"] for n in comp_nodes) / len(comp_nodes)
            selected.append((illicit_cnt, mean_prob, comp_nodes))
            if len(selected) >= top_k_clusters:
                break

    if not selected:
        comps = sorted(nx.weakly_connected_components(G), key=len, reverse=True)[:top_k_clusters]
        selected = [
            (
                sum(1 for n in c if G.nodes[n]["label"] == 1),
                sum(G.nodes[n]["gnn_prob"] for n in c) / max(len(c), 1),
                set(c),
            )
            for c in comps
            if len(c) >= 2
        ]

    summaries: list[dict[str, Any]] = []
    union_nodes: set[int] = set()
    for idx, (illicit_cnt, mean_prob, comp_nodes) in enumerate(selected, start=1):
        union_nodes.update(comp_nodes)
        sub = G.subgraph(comp_nodes)
        degrees = dict(sub.degree())
        hub_node = max(degrees, key=degrees.get) if degrees else None
        time_steps = sorted({G.nodes[n]["time_step"] for n in comp_nodes})
        summaries.append({
            "cluster_rank": idx,
            "num_nodes": len(comp_nodes),
            "num_edges": sub.number_of_edges(),
            "known_illicit_nodes": illicit_cnt,
            "known_licit_nodes": sum(1 for n in comp_nodes if G.nodes[n]["label"] == 0),
            "unknown_nodes": sum(1 for n in comp_nodes if G.nodes[n]["label"] == -1),
            "mean_gnn_illicit_prob": round(float(mean_prob), 4),
            "time_steps": time_steps,
            "hub_txId": G.nodes[hub_node]["txId"] if hub_node is not None else None,
            "hub_degree": degrees.get(hub_node, 0) if hub_node is not None else 0,
            "density": round(float(nx.density(sub)), 4),
        })

    return G.subgraph(union_nodes).copy(), summaries


def render_suspicious_clusters_png(
    cluster_graph: nx.DiGraph,
    summaries: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot extracted suspicious transaction components colored by true class & GNN suspicion."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 7), dpi=150)

    if cluster_graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No qualifying clusters found", ha="center", va="center")
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return output_path

    pos = nx.spring_layout(cluster_graph, seed=42, k=0.45)

    colors = []
    sizes = []
    for n in cluster_graph.nodes():
        lbl = cluster_graph.nodes[n]["label"]
        prob = cluster_graph.nodes[n]["gnn_prob"]
        if lbl == 1:
            colors.append("#dc2626")  # red = confirmed illicit
            sizes.append(160)
        elif lbl == 0:
            colors.append("#2563eb")  # blue = confirmed licit
            sizes.append(95)
        elif prob >= 0.7:
            colors.append("#f59e0b")  # amber = unlabeled node flagged high-risk by GNN
            sizes.append(120)
        else:
            colors.append("#9ca3af")  # gray = unlabeled low-risk
            sizes.append(70)

    nx.draw_networkx_edges(
        cluster_graph,
        pos,
        ax=ax,
        alpha=0.35,
        arrows=True,
        arrowsize=9,
        width=0.9,
        edge_color="#475569",
    )
    nx.draw_networkx_nodes(
        cluster_graph,
        pos,
        ax=ax,
        node_color=colors,
        node_size=sizes,
        edgecolors="#0f172a",
        linewidths=0.6,
    )

    # Legend entries
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Confirmed Illicit (class=1)", markerfacecolor="#dc2626", markersize=9),
        plt.Line2D([0], [0], marker="o", color="w", label="Confirmed Licit (class=2)", markerfacecolor="#2563eb", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Unlabeled & GNN p>=0.70", markerfacecolor="#f59e0b", markersize=9),
        plt.Line2D([0], [0], marker="o", color="w", label="Unlabeled & Low Risk", markerfacecolor="#9ca3af", markersize=7),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8.5, frameon=True)

    summary_text = " | ".join(
        f"Cluster #{s['cluster_rank']} (t={s['time_steps']}): {s['num_nodes']} nodes, {s['known_illicit_nodes']} illicit"
        for s in summaries
    )
    ax.set_title(f"Elliptic Bitcoin Test-Window Suspicious Payment Clusters\n{summary_text}", fontsize=11, pad=12)
    ax.axis("off")

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
