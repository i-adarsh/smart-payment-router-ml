"""Leakage-free, point-in-time feature engineering for payment routing.

Crucial invariant: every rolling aggregate (e.g., PSP 1h auth rate, issuer×PSP 24h auth rate)
uses strictly PAST observations (updated AFTER computing features for the current transaction).
This guarantees zero train/serve skew and zero target leakage.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from smart_router.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PSPS


@dataclass
class _RollingBucket:
    """Sliding time-window Bayesian-smoothed rate tracker."""

    window_days: float
    prior_mean: float
    prior_strength: float
    events: deque[tuple[float, float]] = field(default_factory=deque)
    total_sum: float = 0.0

    def _evict(self, now_day: float) -> None:
        cutoff = now_day - self.window_days
        while self.events and self.events[0][0] < cutoff:
            _, val = self.events.popleft()
            self.total_sum -= val

    def peek(self, now_day: float) -> float:
        self._evict(now_day)
        n = len(self.events)
        return (self.total_sum + self.prior_strength * self.prior_mean) / (n + self.prior_strength)

    def push(self, now_day: float, value: float) -> None:
        self._evict(now_day)
        self.events.append((now_day, value))
        self.total_sum += value


class PointInTimeFeatureStore:
    """Online/offline feature store maintaining strictly causal rolling statistics."""

    def __init__(self) -> None:
        self.psp_auth_1h: dict[str, _RollingBucket] = {}
        self.psp_lat_1h: dict[str, _RollingBucket] = {}
        self.issuer_psp_24h: dict[tuple[str, str], _RollingBucket] = {}
        self.fop_reg_6h: dict[tuple[str, str], _RollingBucket] = {}

    def _get_auth_1h(self, psp: str) -> _RollingBucket:
        if psp not in self.psp_auth_1h:
            self.psp_auth_1h[psp] = _RollingBucket(1.0 / 24.0, prior_mean=0.80, prior_strength=15.0)
        return self.psp_auth_1h[psp]

    def _get_lat_1h(self, psp: str) -> _RollingBucket:
        if psp not in self.psp_lat_1h:
            self.psp_lat_1h[psp] = _RollingBucket(
                1.0 / 24.0, prior_mean=PSPS[psp].base_latency_ms, prior_strength=10.0
            )
        return self.psp_lat_1h[psp]

    def _get_issuer_psp(self, issuer: str, psp: str) -> _RollingBucket:
        key = (issuer, psp)
        if key not in self.issuer_psp_24h:
            self.issuer_psp_24h[key] = _RollingBucket(1.0, prior_mean=0.80, prior_strength=10.0)
        return self.issuer_psp_24h[key]

    def _get_fop_reg(self, fop: str, region: str) -> _RollingBucket:
        key = (fop, region)
        if key not in self.fop_reg_6h:
            self.fop_reg_6h[key] = _RollingBucket(0.25, prior_mean=0.80, prior_strength=12.0)
        return self.fop_reg_6h[key]

    def peek_features(self, day: float, psp: str, issuer: str, fop: str, region: str) -> dict[str, float]:
        return {
            "rolling_auth_rate_psp_1h": self._get_auth_1h(psp).peek(day),
            "rolling_latency_psp_1h": self._get_lat_1h(psp).peek(day),
            "rolling_auth_rate_issuer_psp_24h": self._get_issuer_psp(issuer, psp).peek(day),
            "rolling_auth_rate_fop_region_6h": self._get_fop_reg(fop, region).peek(day),
        }

    def update(self, day: float, psp: str, issuer: str, fop: str, region: str, authorized: int, latency_ms: float) -> None:
        self._get_auth_1h(psp).push(day, float(authorized))
        self._get_lat_1h(psp).push(day, float(latency_ms))
        self._get_issuer_psp(issuer, psp).push(day, float(authorized))
        self._get_fop_reg(fop, region).push(day, float(authorized))


def build_point_in_time_features(df: pd.DataFrame) -> tuple[pd.DataFrame, PointInTimeFeatureStore]:
    """Build strictly causal features from a time-sorted transaction dataframe."""
    if not df["day"].is_monotonic_increasing:
        df = df.sort_values("day", kind="mergesort").reset_index(drop=True)

    store = PointInTimeFeatureStore()
    n = len(df)
    r_psp_auth = np.empty(n, dtype=np.float32)
    r_psp_lat = np.empty(n, dtype=np.float32)
    r_iss_psp = np.empty(n, dtype=np.float32)
    r_fop_reg = np.empty(n, dtype=np.float32)

    days = df["day"].to_numpy()
    psps = df["psp"].to_numpy()
    issuers = df["issuer"].to_numpy()
    fops = df["fop"].to_numpy()
    regions = df["region"].to_numpy()
    auths = df["authorized"].to_numpy()
    lats = df["latency_ms"].to_numpy()

    for i in range(n):
        d = float(days[i])
        p, iss, f, reg = str(psps[i]), str(issuers[i]), str(fops[i]), str(regions[i])
        # Peek BEFORE push -> zero leakage of current transaction's outcome!
        feats = store.peek_features(d, p, iss, f, reg)
        r_psp_auth[i] = feats["rolling_auth_rate_psp_1h"]
        r_psp_lat[i] = feats["rolling_latency_psp_1h"]
        r_iss_psp[i] = feats["rolling_auth_rate_issuer_psp_24h"]
        r_fop_reg[i] = feats["rolling_auth_rate_fop_region_6h"]
        store.update(d, p, iss, f, reg, int(auths[i]), float(lats[i]))

    out = df.copy()
    out["log_amount"] = np.log1p(out["amount_usd"].astype(np.float32))
    angles = 2.0 * np.pi * out["hour"].astype(np.float32) / 24.0
    out["hour_sin"] = np.sin(angles)
    out["hour_cos"] = np.cos(angles)
    out["psp_fee_bps"] = out["psp"].map(lambda k: PSPS[k].fee_bps).astype(np.float32)
    out["psp_fee_fixed_usd"] = out["psp"].map(lambda k: PSPS[k].fee_fixed_usd).astype(np.float32)
    out["psp_base_latency_ms"] = out["psp"].map(lambda k: PSPS[k].base_latency_ms).astype(np.float32)
    out["rolling_auth_rate_psp_1h"] = r_psp_auth
    out["rolling_latency_psp_1h"] = r_psp_lat
    out["rolling_auth_rate_issuer_psp_24h"] = r_iss_psp
    out["rolling_auth_rate_fop_region_6h"] = r_fop_reg
    return out, store


def model_feature_columns() -> list[str]:
    return list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)


def chargeback_feature_columns() -> list[str]:
    return [
        "amount_usd",
        "log_amount",
        "is_recurring",
        "is_3ds_enabled",
        "customer_tenure_days",
        "prior_declines_24h",
        "device_risk_score",
        "fop",
        "surface",
        "region",
    ]
