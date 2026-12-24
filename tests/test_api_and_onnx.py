"""API integration, security header, input validation, and ONNX serving tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from smart_router.serve import app, state


def _valid_payload() -> dict[str, object]:
    return {
        "tx_id": "test_tx_42",
        "amount_usd": 120.5,
        "surface": "youtube",
        "region": "EU",
        "fop": "card_credit",
        "issuer": "bin_03",
        "card_network": "visa",
        "hour": 16,
        "is_recurring": 1,
        "is_3ds_enabled": 1,
        "customer_tenure_days": 300.0,
        "prior_declines_24h": 0,
        "device_risk_score": 0.09,
    }


def test_route_endpoint_returns_valid_ranking_and_security_headers() -> None:
    state.load()
    with TestClient(app) as client:
        resp = client.post("/route", json=_valid_payload())
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("Cache-Control") == "no-store"
        body = resp.json()
        assert body["selected_psp"] == body["ranked_candidates"][0]["psp"]
        assert len(body["ranked_candidates"]) == 4


def test_route_rejects_malformed_tx_id_and_unknown_region() -> None:
    with TestClient(app) as client:
        bad = _valid_payload()
        bad["tx_id"] = "../evil;rm -rf"
        assert client.post("/route", json=bad).status_code == 422

        bad2 = _valid_payload()
        bad2["region"] = "MARS"
        assert client.post("/route", json=bad2).status_code == 422
