"""Tests for multi-objective EV ranking, bandit outage recovery, and circuit breaker."""

from __future__ import annotations

from smart_router.policy import BanditOutageRouter, expected_net_value_usd, score_candidates


def test_multi_objective_ev_beats_fee_only_when_auth_differs() -> None:
    # Expensive PSP (psp_alpha) has high auth rate; cheap PSP (psp_delta) has poor auth rate.
    candidates = [
        {"psp": "psp_delta", "amount_usd": 200.0, "p_auth": 0.60, "p_chargeback": 0.01},
        {"psp": "psp_alpha", "amount_usd": 200.0, "p_auth": 0.92, "p_chargeback": 0.01},
    ]
    ev_ranked = score_candidates(candidates, mode="multi_objective_ev")
    fee_ranked = score_candidates(candidates, mode="min_fee")
    assert ev_ranked[0]["psp"] == "psp_alpha"
    assert fee_ranked[0]["psp"] == "psp_delta"
    assert expected_net_value_usd(0.92, 200.0, "psp_alpha", 0.01) > expected_net_value_usd(0.60, 200.0, "psp_delta", 0.01)


def test_circuit_breaker_trips_and_routes_around_failed_psp() -> None:
    router = BanditOutageRouter(failure_trip_threshold=4, cooldown_txs=20, blend_weight_online=0.7)
    for _ in range(4):
        router.observe("NA", "psp_alpha", authorized=0)
    chosen, tripped = router.select_psp(
        region="NA",
        eligible=["psp_alpha", "psp_beta", "psp_gamma"],
        ml_p_auth={"psp_alpha": 0.95, "psp_beta": 0.85, "psp_gamma": 0.82},
        amount_usd=100.0,
    )
    assert tripped is True
    assert chosen != "psp_alpha"
