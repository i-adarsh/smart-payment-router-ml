"""Tests for PSI drift detector and fail-closed promotion gate."""

from __future__ import annotations

import numpy as np

from smart_router.monitoring import evaluate_promotion_gate, population_stability_index


def test_psi_distinguishes_stable_vs_shifted_distributions() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(100.0, 15.0, size=2000)
    stable = rng.normal(100.0, 15.0, size=2000)
    shifted = rng.normal(125.0, 18.0, size=2000)
    assert population_stability_index(ref, stable) < 0.10
    assert population_stability_index(ref, shifted) >= 0.25


def test_promotion_gate_rejects_poor_calibration_or_onnx_drift() -> None:
    good_metrics = {"roc_auc": 0.78, "ece": 0.02, "brier": 0.14}
    slices = {"NA": {"ece": 0.03}, "EU": {"ece": 0.04}}
    ok = evaluate_promotion_gate(good_metrics, slices, ev_lift_over_static=1.2, onnx_max_diff=1e-6, p99_inference_ms=1.5)
    assert ok["decision"] == "PROMOTE"

    bad = evaluate_promotion_gate(good_metrics, slices, ev_lift_over_static=1.2, onnx_max_diff=0.05, p99_inference_ms=1.5)
    assert bad["decision"] == "REJECT"
    assert bad["checks"]["onnx_parity"]["passed"] is False
