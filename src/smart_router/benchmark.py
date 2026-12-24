"""Latency benchmark against the in-process FastAPI + ONNX Runtime router."""

from __future__ import annotations

import json
import time

import numpy as np
from fastapi.testclient import TestClient

from smart_router.config import REPORTS_DIR
from smart_router.serve import app, state


def run_benchmark(n_requests: int = 300) -> dict[str, float]:
    state.load()
    payload = {
        "tx_id": "bench_001",
        "amount_usd": 149.99,
        "surface": "cloud",
        "region": "EU",
        "fop": "card_credit",
        "issuer": "bin_04",
        "card_network": "visa",
        "hour": 14,
        "is_recurring": 1,
        "is_3ds_enabled": 1,
        "customer_tenure_days": 420.0,
        "prior_declines_24h": 0,
        "device_risk_score": 0.08,
    }
    latencies = []
    with TestClient(app) as client:
        for _ in range(20):
            client.post("/route", json=payload)
        for i in range(n_requests):
            payload["tx_id"] = f"bench_{i:04d}"
            t0 = time.perf_counter()
            r = client.post("/route", json=payload)
            assert r.status_code == 200
            latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies)
    stats = {
        "n_requests": n_requests,
        "http_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "http_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "http_p99_ms": round(float(np.percentile(arr, 99)), 3),
        "rps_single_thread": round(float(n_requests / (np.sum(arr) / 1000.0)), 1),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "http_benchmark.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    run_benchmark()
