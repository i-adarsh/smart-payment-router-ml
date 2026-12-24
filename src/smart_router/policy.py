"""Routing policies: Expected Net Value ranker, baselines, Discounted Thompson Sampling, and circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from smart_router.config import LATENCY_PENALTY_USD_PER_100MS, PSPS


def expected_net_value_usd(
    p_auth: float,
    amount_usd: float,
    psp: str,
    p_chargeback: float = 0.015,
    expected_latency_ms: float | None = None,
) -> float:
    """Multi-objective expected net value for routing a payment through `psp`.

    E[Net] = P(auth) * (amount - fee_bps * amount - fee_fixed - P(cb) * (amount + cb_fee))
             - latency_penalty
    """
    spec = PSPS[psp]
    lat = spec.base_latency_ms if expected_latency_ms is None else expected_latency_ms
    fee = amount_usd * spec.fee_bps / 10000.0 + spec.fee_fixed_usd
    expected_cb = p_chargeback * (amount_usd + spec.chargeback_fee_usd)
    latency_penalty = LATENCY_PENALTY_USD_PER_100MS * (lat / 100.0)
    return float(p_auth * (amount_usd - fee - expected_cb) - latency_penalty)


def score_candidates(
    candidates: list[dict[str, Any]],
    mode: str = "multi_objective_ev",
) -> list[dict[str, Any]]:
    """Rank eligible (PSP, FOP) candidates by the requested optimization objective."""
    scored: list[dict[str, Any]] = []
    for c in candidates:
        psp = c["psp"]
        spec = PSPS[psp]
        fee = c["amount_usd"] * spec.fee_bps / 10000.0 + spec.fee_fixed_usd
        ev = expected_net_value_usd(
            p_auth=c["p_auth"],
            amount_usd=c["amount_usd"],
            psp=psp,
            p_chargeback=c.get("p_chargeback", 0.015),
            expected_latency_ms=c.get("expected_latency_ms", spec.base_latency_ms),
        )
        if mode == "multi_objective_ev":
            score = ev
        elif mode == "max_auth":
            score = c["p_auth"]
        elif mode == "min_fee":
            score = -fee
        elif mode == "static_priority":
            priority = {"psp_alpha": 4.0, "psp_beta": 3.0, "psp_gamma": 2.0, "psp_delta": 1.0}
            score = priority.get(psp, 0.0)
        else:
            raise ValueError(f"Unknown ranking mode: {mode}")
        scored.append({**c, "expected_fee_usd": round(fee, 4), "expected_net_value_usd": round(ev, 4), "score": round(score, 5)})
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored


@dataclass
class _DiscountedBetaArm:
    """Discounted Beta-Bernoulli arm for non-stationary online vendor outages."""

    alpha: float = 8.0
    beta: float = 2.0
    gamma: float = 0.96
    consecutive_failures: int = 0
    cooldown_remaining: int = 0

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.beta(max(self.alpha, 0.5), max(self.beta, 0.5)))

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def update(self, success: int) -> None:
        self.alpha = max(1.0, self.gamma * self.alpha + float(success))
        self.beta = max(1.0, self.gamma * self.beta + float(1 - success))
        if success:
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1


@dataclass
class BanditOutageRouter:
    """Hybrid ML-prior + Discounted Thompson Sampling router with automatic circuit breaker.

    Combines offline calibrated P(auth) with online per-(region, psp) Beta posteriors so
    sudden vendor outages are detected and routed around within dozens of transactions
    without waiting for a full batch model retrain.
    """

    gamma: float = 0.95
    failure_trip_threshold: int = 6
    cooldown_txs: int = 40
    blend_weight_online: float = 0.65
    seed: int = 7
    arms: dict[tuple[str, str], _DiscountedBetaArm] = field(default_factory=dict)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def _arm(self, region: str, psp: str) -> _DiscountedBetaArm:
        key = (region, psp)
        if key not in self.arms:
            self.arms[key] = _DiscountedBetaArm(alpha=8.0, beta=2.0, gamma=self.gamma)
        return self.arms[key]

    def select_psp(
        self,
        region: str,
        eligible: list[str],
        ml_p_auth: dict[str, float],
        amount_usd: float,
        p_cb: float = 0.015,
    ) -> tuple[str, bool]:
        """Return (chosen_psp, circuit_breaker_tripped_any)."""
        available = []
        tripped_any = False
        for psp in eligible:
            arm = self._arm(region, psp)
            if arm.cooldown_remaining > 0:
                arm.cooldown_remaining -= 1
                tripped_any = True
                continue
            available.append(psp)

        # Fail-open fallback: if every PSP is in cooldown, probe the healthiest mean arm.
        if not available:
            best_fallback = max(eligible, key=lambda p: self._arm(region, p).mean)
            return best_fallback, True

        best_psp = available[0]
        best_ev = -1e18
        for psp in available:
            arm = self._arm(region, psp)
            sampled_online = arm.sample(self._rng)
            blended_p = (
                (1.0 - self.blend_weight_online) * ml_p_auth[psp]
                + self.blend_weight_online * sampled_online
            )
            ev = expected_net_value_usd(blended_p, amount_usd, psp, p_chargeback=p_cb)
            if ev > best_ev:
                best_ev = ev
                best_psp = psp
        return best_psp, tripped_any

    def observe(self, region: str, psp: str, authorized: int) -> None:
        arm = self._arm(region, psp)
        arm.update(authorized)
        if arm.consecutive_failures >= self.failure_trip_threshold and arm.cooldown_remaining == 0:
            arm.cooldown_remaining = self.cooldown_txs
            arm.consecutive_failures = 0
