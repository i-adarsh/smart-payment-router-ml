"""End-to-end automated training, evaluation, ONNX export, drift check, and registry pipeline."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smart_router.config import (
    ARTIFACTS_DIR,
    MODEL_REGISTRY_PATH,
    NUMERIC_FEATURES,
    PSPS,
    REPORTS_DIR,
)
from smart_router.evaluation import doubly_robust_policy_value, evaluate_predictions, evaluate_slices
from smart_router.features import build_point_in_time_features, chargeback_feature_columns
from smart_router.models import (
    OnnxCalibratedPredictor,
    PlattCalibrator,
    export_lgbm_to_onnx,
    train_auth_models,
    train_chargeback_model,
)
from smart_router.monitoring import compute_drift_report, evaluate_promotion_gate
from smart_router.plots import (
    save_calibration_plot,
    save_latency_histogram,
    save_outage_recovery_plot,
    save_policy_pareto_plot,
)
from smart_router.policy import BanditOutageRouter, expected_net_value_usd
from smart_router.simulator import eligible_psps, generate_payment_dataset, true_auth_probability


def _score_counterfactual_policies(
    df: pd.DataFrame,
    models,
    cb_enc,
    cb_model,
) -> tuple[dict[str, dict[str, float]], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate routing policies on held-out test set using exact simulator truth."""
    rng = np.random.default_rng(123)
    # Precompute predicted P(chargeback | tx)
    cb_x = cb_enc.transform(df)
    p_cb_pred = cb_model.predict_proba(cb_x)[:, 1]

    # Build candidate matrix for every (tx, eligible psp)
    n = len(df)
    cand_rows: list[dict[str, Any]] = []
    offsets: list[tuple[int, int]] = []
    records = df.to_dict("records")
    for row in records:
        start = len(cand_rows)
        for psp in eligible_psps(row["region"]):
            spec = PSPS[psp]
            cand_rows.append(
                {
                    **row,
                    "psp": psp,
                    "psp_fee_bps": spec.fee_bps,
                    "psp_fee_fixed_usd": spec.fee_fixed_usd,
                    "psp_base_latency_ms": spec.base_latency_ms,
                }
            )
        offsets.append((start, len(cand_rows)))

    cand_df = pd.DataFrame(cand_rows)
    x_cand = models.encoder.transform(cand_df)
    p_auth_all = models.lgb_calibrator.transform(models.lgb_model.predict_proba(x_cand)[:, 1])
    psp_arr = cand_df["psp"].to_numpy()

    policy_names = ["Static Priority", "Min Fee", "Max Auth Rate", "Multi-Obj EV (ML)", "ML + Bandit + CB"]
    stats = {k: {"auth": 0.0, "fee_sum": 0.0, "vol_auth": 0.0, "net_sum": 0.0} for k in policy_names}
    bandit = BanditOutageRouter(gamma=0.93, failure_trip_threshold=5, cooldown_txs=35, blend_weight_online=0.68)

    ml_target_actions = np.empty(n, dtype=object)
    ml_q_target = np.empty(n, dtype=np.float64)
    ml_q_logged = np.empty(n, dtype=np.float64)

    # Track rolling outage window metrics (NA/EU rows during injected outage)
    outage_static, outage_ml, outage_bandit = [], [], []

    for i, (row, (s, e)) in enumerate(zip(records, offsets)):
        psps_i = [str(p) for p in psp_arr[s:e]]
        p_hat_i = {psps_i[j]: float(p_auth_all[s + j]) for j in range(e - s)}
        amt = float(row["amount_usd"])
        pcb_pred = float(p_cb_pred[i])
        pcb_true = float(row["true_p_cb"])
        outage_win = bool(row["outage_window"])

        true_p = {
            psp: true_auth_probability(
                psp=psp,
                fop=row["fop"],
                region=row["region"],
                surface=row["surface"],
                issuer=row["issuer"],
                card_network=row["card_network"],
                amount_usd=amt,
                is_recurring=int(row["is_recurring"]),
                is_3ds_enabled=int(row["is_3ds_enabled"]),
                device_risk_score=float(row["device_risk_score"]),
                customer_tenure_days=float(row["customer_tenure_days"]),
                prior_declines_24h=int(row["prior_declines_24h"]),
                hour=int(row["hour"]),
                day=float(row["day"]),
                outage_active=(outage_win and psp == "psp_alpha"),
            )
            for psp in psps_i
        }

        choices = {
            "Static Priority": psps_i[0],
            "Min Fee": min(psps_i, key=lambda p: amt * PSPS[p].fee_bps / 10000.0 + PSPS[p].fee_fixed_usd),
            "Max Auth Rate": max(psps_i, key=lambda p: p_hat_i[p]),
            "Multi-Obj EV (ML)": max(psps_i, key=lambda p: expected_net_value_usd(p_hat_i[p], amt, p, pcb_pred)),
        }
        bandit_psp, _ = bandit.select_psp(row["region"], psps_i, p_hat_i, amt, pcb_pred)
        choices["ML + Bandit + CB"] = bandit_psp

        ml_choice = choices["Multi-Obj EV (ML)"]
        ml_target_actions[i] = ml_choice
        ml_q_target[i] = expected_net_value_usd(p_hat_i[ml_choice], amt, ml_choice, pcb_pred)
        logged_p = row["psp"]
        ml_q_logged[i] = expected_net_value_usd(p_hat_i[logged_p], amt, logged_p, pcb_pred)

        for pname, psp in choices.items():
            pa = true_p[psp]
            spec = PSPS[psp]
            fee = amt * spec.fee_bps / 10000.0 + spec.fee_fixed_usd
            net = pa * (amt - fee - pcb_true * (amt + spec.chargeback_fee_usd))
            stats[pname]["auth"] += pa
            stats[pname]["fee_sum"] += pa * fee
            stats[pname]["vol_auth"] += pa * amt
            stats[pname]["net_sum"] += net
            if pname == "ML + Bandit + CB":
                realized_auth = int(rng.random() < pa)
                bandit.observe(row["region"], psp, realized_auth)

        if outage_win:
            outage_static.append(true_p[choices["Static Priority"]])
            outage_ml.append(true_p[choices["Multi-Obj EV (ML)"]])
            outage_bandit.append(true_p[choices["ML + Bandit + CB"]])

    summary = {
        pname: {
            "auth_rate": round(v["auth"] / n, 5),
            "avg_fee_bps": round(10000.0 * v["fee_sum"] / max(v["vol_auth"], 1e-9), 2),
            "mean_net_value_usd": round(v["net_sum"] / n, 4),
        }
        for pname, v in stats.items()
    }

    # Build rolling curves for outage window plot
    win = max(25, len(outage_static) // 16) if outage_static else 25
    centers, s_roll, m_roll, b_roll = [], [], [], []
    if len(outage_static) >= win:
        step = max(1, win // 2)
        for start in range(0, len(outage_static) - win + 1, step):
            centers.append(start + win // 2)
            s_roll.append(float(np.mean(outage_static[start : start + win])))
            m_roll.append(float(np.mean(outage_ml[start : start + win])))
            b_roll.append(float(np.mean(outage_bandit[start : start + win])))
    if centers:
        save_outage_recovery_plot(centers, s_roll, m_roll, b_roll, REPORTS_DIR / "outage_recovery.png")

    return summary, ml_target_actions, ml_q_target, ml_q_logged


def run_pipeline(n_tx: int | None = None, seed: int = 42) -> dict[str, Any]:
    n_tx = n_tx or int(os.getenv("ROUTER_N_TX", "45000"))
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Simulating {n_tx:,} chronological payment transactions...")
    raw_df = generate_payment_dataset(n_tx=n_tx, seed=seed, horizon_days=45)
    df, _ = build_point_in_time_features(raw_df)

    # Strict chronological split: 60% train, 15% val (calibration + early stop), 25% test (includes outage window)
    n = len(df)
    tr_end = int(n * 0.60)
    va_end = int(n * 0.75)
    train_df = df.iloc[:tr_end].reset_index(drop=True)
    val_df = df.iloc[tr_end:va_end].reset_index(drop=True)
    test_df = df.iloc[va_end:].reset_index(drop=True)

    print(f"[2/6] Training LogisticRegression, LightGBM, XGBoost + chargeback model...")
    models = train_auth_models(train_df, val_df, seed=seed)
    cb_cols = chargeback_feature_columns()
    cb_num = [c for c in cb_cols if c not in ("fop", "surface", "region")]
    cb_cat = ["fop", "surface", "region"]
    cb_enc, cb_model = train_chargeback_model(train_df, cb_num, cb_cat, seed=seed)

    print("[3/6] Exporting LightGBM to ONNX and checking numerical parity...")
    x_test = models.encoder.transform(test_df)
    y_test = test_df["authorized"].to_numpy(dtype=np.int32)
    onnx_path = ARTIFACTS_DIR / "auth_lgbm.onnx"
    onnx_max_diff = export_lgbm_to_onnx(models.lgb_model, models.encoder.output_dim, onnx_path, x_test[:500])
    models.encoder.save(ARTIFACTS_DIR / "auth_encoder.json")
    (ARTIFACTS_DIR / "auth_calibrator.json").write_text(json.dumps(models.lgb_calibrator.to_dict(), indent=2))
    cb_enc.save(ARTIFACTS_DIR / "cb_encoder.json")
    cb_onnx_path = ARTIFACTS_DIR / "cb_lgbm.onnx"
    cb_diff = export_lgbm_to_onnx(cb_model, cb_enc.output_dim, cb_onnx_path, cb_enc.transform(test_df.iloc[:200]))

    # Benchmark single-request CPU ONNX latency
    predictor = OnnxCalibratedPredictor(onnx_path, models.encoder, models.lgb_calibrator)
    lat_samples = np.empty(600, dtype=np.float64)
    for i in range(600):
        xi = x_test[i % len(x_test) : (i % len(x_test)) + 1]
        t0 = time.perf_counter()
        predictor.predict_batch(xi)
        lat_samples[i] = (time.perf_counter() - t0) * 1000.0
    lat_stats = {
        "p50_ms": round(float(np.percentile(lat_samples, 50)), 3),
        "p95_ms": round(float(np.percentile(lat_samples, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_samples, 99)), 3),
    }

    print("[4/6] Evaluating calibration, slices, drift, and counterfactual policies...")
    lr_probs = models.logreg.predict_proba(models.logreg_scaler.transform(x_test))[:, 1]
    lgb_raw = models.lgb_model.predict_proba(x_test)[:, 1]
    lgb_cal = models.lgb_calibrator.transform(lgb_raw)
    xgb_cal = models.xgb_calibrator.transform(models.xgb_model.predict_proba(x_test)[:, 1])

    m_lr = evaluate_predictions(y_test, lr_probs)
    m_lgb_raw = evaluate_predictions(y_test, lgb_raw)
    m_lgb_cal = evaluate_predictions(y_test, lgb_cal)
    m_xgb_cal = evaluate_predictions(y_test, xgb_cal)

    test_eval_df = test_df.copy()
    test_eval_df["pred_lgb_cal"] = lgb_cal
    # Evaluate on non-outage test rows for stationary promotion gate + report full test too
    stationary_mask = test_eval_df["outage_window"] == 0
    m_stationary = evaluate_predictions(
        test_eval_df.loc[stationary_mask, "authorized"].to_numpy(),
        test_eval_df.loc[stationary_mask, "pred_lgb_cal"].to_numpy(),
    )
    region_slices = evaluate_slices(test_eval_df.loc[stationary_mask], "pred_lgb_cal", "region")

    policy_summary, ml_actions, ml_q_target, ml_q_logged = _score_counterfactual_policies(
        test_df, models, cb_enc, cb_model
    )
    ope_ml = doubly_robust_policy_value(
        logged_actions=test_df["psp"].to_numpy(),
        target_actions=ml_actions,
        rewards=test_df["net_value_usd"].to_numpy(dtype=np.float64),
        propensities=test_df["propensity"].to_numpy(dtype=np.float64),
        q_hat_target=ml_q_target,
        q_hat_logged=ml_q_logged,
    )
    ev_lift = policy_summary["Multi-Obj EV (ML)"]["mean_net_value_usd"] - policy_summary["Static Priority"]["mean_net_value_usd"]

    drift_report = compute_drift_report(train_df, test_df, list(NUMERIC_FEATURES))
    gate_report = evaluate_promotion_gate(
        metrics=m_lgb_cal,
        slice_metrics=region_slices,
        ev_lift_over_static=ev_lift,
        onnx_max_diff=max(onnx_max_diff, cb_diff),
        p99_inference_ms=lat_stats["p99_ms"],
    )

    print("[5/6] Generating plots under reports/...")
    save_calibration_plot(
        {
            "LightGBM (Raw)": m_lgb_raw["reliability_curve"],
            "LightGBM (Platt)": m_lgb_cal["reliability_curve"],
            "XGBoost (Platt)": m_xgb_cal["reliability_curve"],
            "LogReg": m_lr["reliability_curve"],
        },
        {
            "LightGBM (Raw)": m_lgb_raw["ece"],
            "LightGBM (Platt)": m_lgb_cal["ece"],
            "XGBoost (Platt)": m_xgb_cal["ece"],
            "LogReg": m_lr["ece"],
        },
        REPORTS_DIR / "calibration_curve.png",
    )
    save_policy_pareto_plot(policy_summary, REPORTS_DIR / "policy_pareto.png")
    save_latency_histogram(lat_samples, REPORTS_DIR / "latency_histogram.png")

    version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    report = {
        "version": version,
        "n_tx": n_tx,
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "model_metrics_full_test": {
            "logreg": {k: v for k, v in m_lr.items() if k != "reliability_curve"},
            "lgbm_raw": {k: v for k, v in m_lgb_raw.items() if k != "reliability_curve"},
            "lgbm_platt": {k: v for k, v in m_lgb_cal.items() if k != "reliability_curve"},
            "xgb_platt": {k: v for k, v in m_xgb_cal.items() if k != "reliability_curve"},
        },
        "stationary_test_metrics": {k: v for k, v in m_stationary.items() if k != "reliability_curve"},
        "region_slices": region_slices,
        "policy_comparison": policy_summary,
        "ev_lift_over_static_usd": round(ev_lift, 4),
        "offline_policy_eval_dr": ope_ml,
        "onnx_parity_max_abs_diff": {"auth_lgbm": onnx_max_diff, "cb_lgbm": cb_diff},
        "inference_latency_ms": lat_stats,
        "drift_report": drift_report,
        "promotion_gate": gate_report,
    }
    (REPORTS_DIR / "eval_summary.json").write_text(json.dumps(report, indent=2))

    # Write JSON model registry (no pickle!)
    registry = {
        "champion_version": version if gate_report["decision"] == "PROMOTE" else None,
        "latest_version": version,
        "gate_decision": gate_report["decision"],
        "auth_onnx": "auth_lgbm.onnx",
        "auth_encoder": "auth_encoder.json",
        "auth_calibrator": "auth_calibrator.json",
        "cb_onnx": "cb_lgbm.onnx",
        "cb_encoder": "cb_encoder.json",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    MODEL_REGISTRY_PATH.write_text(json.dumps(registry, indent=2))
    print(f"[6/6] Done! Gate={gate_report['decision']} | p99={lat_stats['p99_ms']}ms | EV lift=${ev_lift:+.3f}/tx")
    return report


if __name__ == "__main__":
    run_pipeline()
