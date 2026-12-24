"""Generate crisp diagnostic and executive evaluation plots saved under reports/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_calibration_plot(curves: dict[str, list[dict[str, float]]], eces: dict[str, float], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=160)
    ax.plot([0, 1], [0, 1], "--", color="#5f6368", linewidth=1.2, label="Perfect calibration")
    palette = {"LightGBM (Raw)": "#ea4335", "LightGBM (Platt)": "#1a73e8", "XGBoost (Platt)": "#34a853", "LogReg": "#fbbc04"}
    for name, curve in curves.items():
        if not curve:
            continue
        xs = [p["confidence"] for p in curve]
        ys = [p["accuracy"] for p in curve]
        ax.plot(xs, ys, marker="o", linewidth=1.8, color=palette.get(name, "#202124"), label=f"{name} (ECE={eces[name]:.3f})")
    ax.set_xlabel("Mean predicted P(authorized)")
    ax.set_ylabel("Observed authorization rate")
    ax.set_title("Reliability Diagram — Before vs. After Platt Calibration")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_policy_pareto_plot(policy_results: dict[str, dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.7), dpi=160)
    colors = ["#5f6368", "#fbbc04", "#ea4335", "#1a73e8", "#34a853"]
    offsets = {
        "Static Priority": (-10, 12),
        "Min Fee": (10, -2),
        "Max Auth Rate": (-95, 8),
        "Multi-Obj EV (ML)": (10, -4),
        "ML + Bandit + CB": (10, -10),
    }
    xs_all, ys_all = [], []
    for idx, (label, res) in enumerate(policy_results.items()):
        x = res["avg_fee_bps"]
        y = res["auth_rate"] * 100.0
        xs_all.append(x)
        ys_all.append(y)
        ax.scatter(x, y, s=135, color=colors[idx % len(colors)], zorder=4, edgecolors="#202124", linewidths=0.7)
        dx, dy = offsets.get(label, (8, 4))
        ha = "right" if dx < 0 else "left"
        ax.annotate(
            f"{label}\n(${res['mean_net_value_usd']:.2f}/tx)",
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.8,
        )
    ax.set_xlim(min(xs_all) - 18, max(xs_all) + 38)
    ax.set_ylim(min(ys_all) - 1.0, max(ys_all) + 1.2)
    ax.set_xlabel("Average processing fee (bps on authorized volume)")
    ax.set_ylabel("Authorization rate (%)")
    ax.set_title("Policy Trade-off: Authorization Rate vs. Processing Cost")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_outage_recovery_plot(
    window_centers: list[int],
    static_auth: list[float],
    ml_auth: list[float],
    bandit_auth: list[float],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    ax.plot(window_centers, [v * 100 for v in static_auth], color="#ea4335", linewidth=1.7, label="Static priority")
    ax.plot(window_centers, [v * 100 for v in ml_auth], color="#fbbc04", linewidth=1.7, label="Static ML (no bandit)")
    ax.plot(window_centers, [v * 100 for v in bandit_auth], color="#1a73e8", linewidth=2.1, label="Hybrid ML + Bandit + Circuit Breaker")
    ax.set_xlabel("Outage transaction index (NA/EU psp_alpha outage window)")
    ax.set_ylabel("Rolling authorization rate (%)")
    ax.set_title("Online Outage Resilience: Auth Rate During Injected Vendor Degradation")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_latency_histogram(latencies_ms: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
    ax.hist(latencies_ms, bins=40, color="#1a73e8", alpha=0.82, edgecolor="white")
    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    for val, lbl, col in [(p50, f"p50={p50:.2f}ms", "#34a853"), (p95, f"p95={p95:.2f}ms", "#fbbc04"), (p99, f"p99={p99:.2f}ms", "#ea4335")]:
        ax.axvline(val, color=col, linestyle="--", linewidth=1.6, label=lbl)
    ax.set_xlabel("Single-request ONNX inference latency (ms)")
    ax.set_ylabel("Request count")
    ax.set_title("ONNX Runtime CPU Inference Latency Distribution")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
