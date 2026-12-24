"""Calibration metrics, slice diagnostics, and unbiased offline policy evaluation (IPS / Doubly Robust)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute ECE and per-bin reliability curve stats."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve: list[dict[str, float]] = []
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not np.any(mask):
            continue
        conf = float(np.mean(y_prob[mask]))
        acc = float(np.mean(y_true[mask]))
        frac = float(np.sum(mask)) / max(n, 1)
        ece += frac * abs(acc - conf)
        curve.append({"bin_mid": round((lo + hi) / 2.0, 3), "confidence": round(conf, 4), "accuracy": round(acc, 4), "count": int(np.sum(mask))})
    return float(ece), curve


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    y_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    ece, curve = expected_calibration_error(y_true, y_clip)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_clip)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_clip)), 5),
        "log_loss": round(float(log_loss(y_true, y_clip)), 5),
        "brier": round(float(brier_score_loss(y_true, y_clip)), 5),
        "ece": round(ece, 5),
        "reliability_curve": curve,
    }


def evaluate_slices(df: pd.DataFrame, prob_col: str, slice_col: str = "region") -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for val, grp in df.groupby(slice_col):
        if grp["authorized"].nunique() < 2 or len(grp) < 30:
            continue
        m = evaluate_predictions(grp["authorized"].to_numpy(), grp[prob_col].to_numpy())
        out[str(val)] = {
            "count": int(len(grp)),
            "roc_auc": m["roc_auc"],
            "brier": m["brier"],
            "ece": m["ece"],
            "actual_auth_rate": round(float(grp["authorized"].mean()), 4),
            "pred_auth_rate": round(float(grp[prob_col].mean()), 4),
        }
    return out


def doubly_robust_policy_value(
    logged_actions: np.ndarray,
    target_actions: np.ndarray,
    rewards: np.ndarray,
    propensities: np.ndarray,
    q_hat_target: np.ndarray,
    q_hat_logged: np.ndarray,
    max_weight: float = 15.0,
) -> dict[str, float]:
    """Compare target routing policy vs. logging policy using IPS, SNIPS, and Doubly Robust estimators.

    Weight clipping (`max_weight`) trades a small variance reduction bias for stability.
    """
    match = (logged_actions == target_actions).astype(np.float64)
    w = np.clip(match / np.maximum(propensities, 1e-4), 0.0, max_weight)
    ips = float(np.mean(w * rewards))
    snips = float(np.sum(w * rewards) / max(np.sum(w), 1e-9))
    dr = float(np.mean(q_hat_target + w * (rewards - q_hat_logged)))
    # Effective sample size (Kish's ESS) quantifies overlap between target and logging policy.
    ess = float((np.sum(w) ** 2) / max(np.sum(w ** 2), 1e-9))
    return {
        "ips_mean_reward": round(ips, 4),
        "snips_mean_reward": round(snips, 4),
        "dr_mean_reward": round(dr, 4),
        "effective_sample_size": round(ess, 1),
        "match_rate": round(float(np.mean(match)), 4),
    }
