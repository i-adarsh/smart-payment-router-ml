"""Domain configuration for PSP fee schedules, FOP types, regions, and paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
MODEL_REGISTRY_PATH = ARTIFACTS_DIR / "registry.json"


@dataclass(frozen=True)
class PSPSpec:
    name: str
    fee_bps: float          # Basis points (1 bps = 0.01%) on authorized volume
    fee_fixed_usd: float    # Fixed gateway fee per authorization attempt
    base_latency_ms: float
    supported_regions: tuple[str, ...]
    chargeback_fee_usd: float = 15.0


PSPS: dict[str, PSPSpec] = {
    "psp_alpha": PSPSpec(
        name="psp_alpha",
        fee_bps=245.0,
        fee_fixed_usd=0.22,
        base_latency_ms=145.0,
        supported_regions=("NA", "EU", "APAC", "LATAM"),
    ),
    "psp_beta": PSPSpec(
        name="psp_beta",
        fee_bps=195.0,
        fee_fixed_usd=0.16,
        base_latency_ms=175.0,
        supported_regions=("NA", "EU", "APAC", "LATAM"),
    ),
    "psp_gamma": PSPSpec(
        name="psp_gamma",
        fee_bps=155.0,
        fee_fixed_usd=0.11,
        base_latency_ms=210.0,
        supported_regions=("NA", "EU", "APAC"),
    ),
    "psp_delta": PSPSpec(
        name="psp_delta",
        fee_bps=125.0,
        fee_fixed_usd=0.09,
        base_latency_ms=240.0,
        supported_regions=("EU", "APAC", "LATAM"),
    ),
}

SURFACES = ("play", "youtube", "ads", "cloud")
REGIONS = ("NA", "EU", "APAC", "LATAM")
FOPS = ("card_credit", "card_debit", "wallet", "local_rail")
ISSUERS = tuple(f"bin_{i:02d}" for i in range(16))
CARD_NETWORKS = ("visa", "mc", "amex", "local")

# Strict numeric/categorical feature ordering shared by training, ONNX, and serving.
NUMERIC_FEATURES = (
    "amount_usd",
    "log_amount",
    "hour_sin",
    "hour_cos",
    "is_recurring",
    "is_3ds_enabled",
    "customer_tenure_days",
    "prior_declines_24h",
    "device_risk_score",
    "psp_fee_bps",
    "psp_fee_fixed_usd",
    "psp_base_latency_ms",
    "rolling_auth_rate_psp_1h",
    "rolling_auth_rate_issuer_psp_24h",
    "rolling_auth_rate_fop_region_6h",
    "rolling_latency_psp_1h",
)

CATEGORICAL_FEATURES = (
    "psp",
    "fop",
    "surface",
    "region",
    "issuer",
    "card_network",
)

# Delayed chargeback maturity window (simulated days before label is observable).
CHARGEBACK_MATURITY_DAYS = 7

# Latency penalty in USD per 100ms (models checkout abandonment from slow PSPs).
LATENCY_PENALTY_USD_PER_100MS = 0.04

# Promotion thresholds for champion/challenger gate.
PROMOTION_GATES = {
    "min_auc_roc": 0.68,
    "max_ece": 0.045,
    "max_brier": 0.21,
    "min_ev_lift_over_static": 0.015,
    "max_slice_ece": 0.08,
    "max_onnx_prob_diff": 1e-4,
    "max_p99_inference_ms": 10.0,
}
