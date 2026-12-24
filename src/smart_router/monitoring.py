"""Drift detection (PSI), slice regression alerts, and champion/challenger promotion gate."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from smart_router.config import PROMOTION_GATES


def population_stability_index(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """PSI thresholds: <0.10 stable, 0.10-0.25 moderate drift, >=0.25 significant drift."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_drift_report(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    features: list[str],
) -> dict[str, Any]:
    psi_by_feature: dict[str, float] = {}
    alerts: list[str] = []
    for col in features:
        psi = population_stability_index(ref_df[col].to_numpy(dtype=np.float64), curr_df[col].to_numpy(dtype=np.float64))
        psi_by_feature[col] = round(psi, 4)
        if psi >= 0.25:
            alerts.append(f"HIGH_DRIFT:{col}:psi={psi:.3f}")
        elif psi >= 0.10:
            alerts.append(f"MODERATE_DRIFT:{col}:psi={psi:.3f}")
    return {
        "psi_by_feature": psi_by_feature,
        "max_psi": round(max(psi_by_feature.values(), default=0.0), 4),
        "alerts": alerts,
    }


def evaluate_promotion_gate(
    metrics: dict[str, Any],
    slice_metrics: dict[str, dict[str, float]],
    ev_lift_over_static: float,
    onnx_max_diff: float,
    p99_inference_ms: float | None = None,
    gates: dict[str, float] = PROMOTION_GATES,
) -> dict[str, Any]:
    """Fail-closed promotion gate before promoting a challenger model to production."""
    checks: dict[str, dict[str, Any]] = {}
    checks["roc_auc"] = {
        "value": metrics["roc_auc"],
        "threshold": f">= {gates['min_auc_roc']}",
        "passed": metrics["roc_auc"] >= gates["min_auc_roc"],
    }
    checks["ece"] = {
        "value": metrics["ece"],
        "threshold": f"<= {gates['max_ece']}",
        "passed": metrics["ece"] <= gates["max_ece"],
    }
    checks["brier"] = {
        "value": metrics["brier"],
        "threshold": f"<= {gates['max_brier']}",
        "passed": metrics["brier"] <= gates["max_brier"],
    }
    worst_slice_ece = max((s["ece"] for s in slice_metrics.values()), default=0.0)
    checks["worst_slice_ece"] = {
        "value": round(worst_slice_ece, 5),
        "threshold": f"<= {gates['max_slice_ece']}",
        "passed": worst_slice_ece <= gates["max_slice_ece"],
    }
    checks["ev_lift_over_static"] = {
        "value": round(ev_lift_over_static, 5),
        "threshold": f">= {gates['min_ev_lift_over_static']}",
        "passed": ev_lift_over_static >= gates["min_ev_lift_over_static"],
    }
    checks["onnx_parity"] = {
        "value": round(onnx_max_diff, 8),
        "threshold": f"<= {gates['max_onnx_prob_diff']}",
        "passed": onnx_max_diff <= gates["max_onnx_prob_diff"],
    }
    if p99_inference_ms is not None:
        checks["p99_inference_ms"] = {
            "value": round(p99_inference_ms, 3),
            "threshold": f"<= {gates['max_p99_inference_ms']}",
            "passed": p99_inference_ms <= gates["max_p99_inference_ms"],
        }

    all_passed = all(c["passed"] for c in checks.values())
    return {
        "decision": "PROMOTE" if all_passed else "REJECT",
        "checks": checks,
    }
