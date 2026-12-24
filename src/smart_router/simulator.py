"""Realistic synthetic payment transaction simulator with drift, outages, and delayed labels.

Key realism properties that naive IID toy datasets miss:
- Regional + issuer + FOP + PSP affinity interactions (e.g., local rails excel in APAC/LATAM).
- Non-stationary drift across time (gradual issuer tightening + FX/amount mix shift).
- Injected regional PSP outage window so online bandits & circuit breakers are truly tested.
- Delayed chargeback maturity (labels unavailable for the most recent 7 simulated days).
- Realistic logging policy with epsilon exploration so offline IPS/DR evaluation is unbiased.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from smart_router.config import (
    CARD_NETWORKS,
    CHARGEBACK_MATURITY_DAYS,
    FOPS,
    ISSUERS,
    PSPS,
    REGIONS,
    SURFACES,
)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def eligible_psps(region: str) -> list[str]:
    return [name for name, spec in PSPS.items() if region in spec.supported_regions]


def true_auth_probability(
    psp: str,
    fop: str,
    region: str,
    surface: str,
    issuer: str,
    card_network: str,
    amount_usd: float,
    is_recurring: int,
    is_3ds_enabled: int,
    device_risk_score: float,
    customer_tenure_days: float,
    prior_declines_24h: int,
    hour: int,
    day: float,
    outage_active: bool = False,
) -> float:
    """Ground-truth authorization probability for simulation and counterfactual regret."""
    logit = 1.45

    # PSP base capability
    logit += {
        "psp_alpha": 0.48,
        "psp_beta": 0.25,
        "psp_gamma": 0.08,
        "psp_delta": -0.05,
    }[psp]

    # Strong regional/PSP specialization (forces non-trivial routing decisions)
    if region == "NA" and psp == "psp_beta":
        logit += 0.34
    elif region == "EU" and psp == "psp_gamma" and is_3ds_enabled:
        logit += 0.46
    elif region == "APAC" and psp == "psp_delta" and fop == "local_rail":
        logit += 0.72
    elif region == "LATAM" and psp == "psp_delta":
        logit += 0.44
    elif region == "LATAM" and psp == "psp_alpha":
        logit -= 0.15

    # FOP & network interactions
    logit += {"wallet": 0.45, "local_rail": 0.22, "card_credit": 0.12, "card_debit": -0.18}[fop]
    if card_network == "amex" and psp in ("psp_gamma", "psp_delta"):
        logit -= 0.42
    if is_recurring and fop == "card_credit":
        logit += 0.35

    # Surface & amount sensitivity
    if surface == "cloud":
        logit += 0.28
    elif surface == "play":
        logit -= 0.08
    logit -= 0.22 * np.log1p(amount_usd / 40.0)
    logit -= 1.65 * device_risk_score
    logit += 0.28 * np.log1p(customer_tenure_days / 30.0)
    logit -= 0.55 * min(prior_declines_24h, 4)

    # PSD2/3DS2 friction vs liability shift
    if region == "EU" and amount_usd > 60.0 and not is_3ds_enabled:
        logit -= 0.75
    elif is_3ds_enabled and region != "EU":
        logit -= 0.18

    # Mild diurnal pattern
    logit += 0.08 * np.sin(2.0 * np.pi * hour / 24.0)

    # Issuer-specific baseline + temporal drift (simulating bank rule tightening over time)
    issuer_idx = int(issuer.split("_")[1])
    logit += ((issuer_idx % 5) - 2) * 0.16
    if issuer_idx in (3, 7, 11) and day > 24.0:
        logit -= 0.52 * min((day - 24.0) / 10.0, 1.0)

    # Non-stationary outage (e.g., psp_alpha degraded heavily in EU & NA)
    if outage_active:
        logit -= 2.35

    return float(_sigmoid(logit))


def true_chargeback_probability(
    amount_usd: float,
    device_risk_score: float,
    customer_tenure_days: float,
    fop: str,
    is_3ds_enabled: int,
    surface: str,
) -> float:
    """Conditional P(chargeback | authorized)."""
    logit = -4.65
    logit += 2.85 * device_risk_score
    logit += 0.35 * np.log1p(amount_usd / 100.0)
    logit -= 0.42 * np.log1p(customer_tenure_days / 30.0)
    if is_3ds_enabled:
        logit -= 0.65
    if fop == "local_rail":
        logit -= 0.90
    elif fop == "card_debit":
        logit += 0.25
    if surface == "play":
        logit += 0.30
    return float(_sigmoid(logit))


def generate_payment_dataset(
    n_tx: int = 50000,
    seed: int = 42,
    horizon_days: int = 45,
) -> pd.DataFrame:
    """Generate a chronological payment event log with a stochastic logging policy.

    The logging policy mixes legacy static priority (80%) with uniform exploration (20%)
    over eligible PSPs, storing exact `propensity` for unbiased IPS/Doubly-Robust OPE.
    """
    rng = np.random.default_rng(seed)

    # Sorted event timestamps across `horizon_days`
    days = np.sort(rng.uniform(0.0, float(horizon_days), size=n_tx))
    hours = ((days * 24.0) % 24.0).astype(int)

    regions = rng.choice(REGIONS, size=n_tx, p=[0.38, 0.27, 0.23, 0.12])
    surfaces = rng.choice(SURFACES, size=n_tx, p=[0.35, 0.25, 0.28, 0.12])
    fops = rng.choice(FOPS, size=n_tx, p=[0.42, 0.25, 0.20, 0.13])
    issuers = rng.choice(ISSUERS, size=n_tx)
    card_networks = rng.choice(CARD_NETWORKS, size=n_tx, p=[0.46, 0.34, 0.08, 0.12])

    # Surface-conditioned amounts
    base_scales = np.array([{"play": 14.0, "youtube": 16.0, "ads": 180.0, "cloud": 260.0}[s] for s in surfaces])
    amounts = np.clip(rng.lognormal(mean=np.log(base_scales), sigma=0.75), 1.99, 2500.0)
    is_recurring = rng.binomial(1, np.where(surfaces == "youtube", 0.72, 0.38))
    is_3ds = rng.binomial(1, np.where(regions == "EU", 0.68, 0.24))
    tenure = np.clip(rng.exponential(scale=240.0, size=n_tx), 1.0, 2000.0)
    prior_declines = rng.poisson(lam=0.35, size=n_tx)
    risk = np.clip(rng.beta(a=1.6, b=7.5, size=n_tx), 0.0, 1.0)

    # Inject a psp_alpha vendor outage during days [36.0, 39.5] in NA and EU.
    outage_flags = (days >= 36.0) & (days <= 39.5) & np.isin(regions, ["NA", "EU"])

    rows = []
    epsilon = 0.25  # Exploration probability for causal logging hygiene.
    for i in range(n_tx):
        reg = str(regions[i])
        elig = eligible_psps(reg)
        # Legacy static priority prefers psp_alpha > psp_beta > psp_gamma > psp_delta.
        primary = elig[0]
        if rng.random() < epsilon:
            chosen = str(rng.choice(elig))
            prop = epsilon / len(elig) + ((1.0 - epsilon) if chosen == primary else 0.0)
        else:
            chosen = primary
            prop = (1.0 - epsilon) + epsilon / len(elig)

        outage_for_chosen = bool(outage_flags[i] and chosen == "psp_alpha")
        p_auth = true_auth_probability(
            psp=chosen,
            fop=str(fops[i]),
            region=reg,
            surface=str(surfaces[i]),
            issuer=str(issuers[i]),
            card_network=str(card_networks[i]),
            amount_usd=float(amounts[i]),
            is_recurring=int(is_recurring[i]),
            is_3ds_enabled=int(is_3ds[i]),
            device_risk_score=float(risk[i]),
            customer_tenure_days=float(tenure[i]),
            prior_declines_24h=int(prior_declines[i]),
            hour=int(hours[i]),
            day=float(days[i]),
            outage_active=outage_for_chosen,
        )
        authorized = int(rng.random() < p_auth)

        p_cb = true_chargeback_probability(
            amount_usd=float(amounts[i]),
            device_risk_score=float(risk[i]),
            customer_tenure_days=float(tenure[i]),
            fop=str(fops[i]),
            is_3ds_enabled=int(is_3ds[i]),
            surface=str(surfaces[i]),
        )
        # Chargebacks are only observable once the transaction has matured past CHARGEBACK_MATURITY_DAYS.
        cb_matured = int((horizon_days - days[i]) >= CHARGEBACK_MATURITY_DAYS)
        chargeback = int(authorized == 1 and rng.random() < p_cb) if cb_matured else -1

        spec = PSPS[chosen]
        latency_ms = float(
            max(
                45.0,
                rng.normal(
                    spec.base_latency_ms + (380.0 if outage_for_chosen else 0.0),
                    28.0 + (95.0 if outage_for_chosen else 0.0),
                ),
            )
        )
        fee_usd = authorized * (float(amounts[i]) * spec.fee_bps / 10000.0 + spec.fee_fixed_usd)
        cb_cost_usd = (chargeback == 1) * (float(amounts[i]) + spec.chargeback_fee_usd)
        net_value_usd = authorized * float(amounts[i]) - fee_usd - cb_cost_usd

        # Record counterfactual probabilities for exact regret / bandit simulation (NEVER used as features!).
        rows.append(
            {
                "tx_id": f"tx_{i:06d}",
                "day": float(days[i]),
                "hour": int(hours[i]),
                "surface": str(surfaces[i]),
                "region": reg,
                "fop": str(fops[i]),
                "issuer": str(issuers[i]),
                "card_network": str(card_networks[i]),
                "amount_usd": round(float(amounts[i]), 2),
                "is_recurring": int(is_recurring[i]),
                "is_3ds_enabled": int(is_3ds[i]),
                "customer_tenure_days": round(float(tenure[i]), 1),
                "prior_declines_24h": int(prior_declines[i]),
                "device_risk_score": round(float(risk[i]), 4),
                "psp": chosen,
                "propensity": round(float(prop), 6),
                "authorized": authorized,
                "chargeback_matured": cb_matured,
                "chargeback": chargeback,
                "latency_ms": round(latency_ms, 1),
                "fee_usd": round(float(fee_usd), 4),
                "net_value_usd": round(float(net_value_usd), 4),
                "outage_window": int(outage_flags[i]),
                "true_p_auth": round(p_auth, 5),
                "true_p_cb": round(p_cb, 5),
            }
        )

    return pd.DataFrame(rows)
