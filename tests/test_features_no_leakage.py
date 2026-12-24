"""Tests proving point-in-time rolling features never leak the current or future outcomes."""

from __future__ import annotations

import pandas as pd

from smart_router.features import build_point_in_time_features


def _make_rows(last_authorized: int, last_latency: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tx_id": "t1", "day": 1.00, "hour": 1, "surface": "ads", "region": "NA",
                "fop": "card_credit", "issuer": "bin_01", "card_network": "visa", "amount_usd": 50.0,
                "is_recurring": 0, "is_3ds_enabled": 0, "customer_tenure_days": 100.0,
                "prior_declines_24h": 0, "device_risk_score": 0.1, "psp": "psp_alpha",
                "authorized": 1, "latency_ms": 140.0,
            },
            {
                "tx_id": "t2", "day": 1.01, "hour": 2, "surface": "ads", "region": "NA",
                "fop": "card_credit", "issuer": "bin_01", "card_network": "visa", "amount_usd": 75.0,
                "is_recurring": 1, "is_3ds_enabled": 0, "customer_tenure_days": 120.0,
                "prior_declines_24h": 1, "device_risk_score": 0.2, "psp": "psp_alpha",
                "authorized": last_authorized, "latency_ms": last_latency,
            },
        ]
    )


def test_current_row_outcome_does_not_leak_into_own_features() -> None:
    f_ok, _ = build_point_in_time_features(_make_rows(last_authorized=1, last_latency=120.0))
    f_fail, _ = build_point_in_time_features(_make_rows(last_authorized=0, last_latency=999.0))
    cols = [
        "rolling_auth_rate_psp_1h",
        "rolling_latency_psp_1h",
        "rolling_auth_rate_issuer_psp_24h",
        "rolling_auth_rate_fop_region_6h",
    ]
    for col in cols:
        assert f_ok.loc[1, col] == f_fail.loc[1, col], f"Leakage detected in {col}!"
    # And confirm row 1 DID incorporate row 0's observation (prior mean=0.80, strength=15 -> (12+1)/16 = 0.8125)
    assert abs(f_ok.loc[1, "rolling_auth_rate_psp_1h"] - (13.0 / 16.0)) < 1e-5
