"""
tests/test_api.py
~~~~~~~~~~~~~~~~~
Integration tests for the FastAPI server using the HTTPX test client.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from emoecho.api.server import app

client = TestClient(app)


class TestHealth:
    def test_health_200(self):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_fields(self):
        r = client.get("/health")
        body = r.json()
        assert "status" in body
        assert body["status"] == "ok"
        assert "active_waves" in body
        assert "uptime_s" in body


class TestInject:
    def test_inject_200(self):
        r = client.post("/inject", json={"text": "I am happy"})
        assert r.status_code == 200

    def test_inject_returns_state(self):
        r = client.post("/inject", json={"text": "I feel curious"})
        body = r.json()
        assert "state" in body
        state = body["state"]
        for key in ["valence", "dominance", "novelty", "social_orientation", "temporal_focus"]:
            assert key in state, f"Missing key: {key}"

    def test_inject_values_in_range(self):
        r = client.post("/inject", json={"text": "I am ecstatic and thrilled"})
        state = r.json()["state"]
        for key, val in state.items():
            assert -1.0 <= val <= 1.0, f"Value {key}={val} out of range"

    def test_inject_empty_text_422(self):
        r = client.post("/inject", json={"text": ""})
        assert r.status_code == 422

    def test_inject_happy_positive_valence(self):
        r = client.post("/inject", json={"text": "I am very happy and joyful"})
        assert r.json()["state"]["valence"] > 0

    def test_inject_sad_negative_valence(self):
        r = client.post("/inject", json={"text": "I feel devastated and hopeless"})
        assert r.json()["state"]["valence"] < 0


class TestStep:
    def test_step_200(self):
        r = client.post("/step", json={
            "emotion": {
                "valence": 0.5,
                "dominance": 0.3,
                "novelty": 0.4,
                "social_orientation": 0.2,
                "temporal_focus": 0.1,
            }
        })
        assert r.status_code == 200

    def test_step_returns_joint_positions(self):
        r = client.post("/step", json={
            "emotion": {
                "valence": 0.0,
                "dominance": 0.0,
                "novelty": 0.0,
                "social_orientation": 0.0,
                "temporal_focus": 0.0,
            }
        })
        body = r.json()
        assert "joint_positions" in body
        assert "joint_names" in body
        assert "feasible" in body
        assert len(body["joint_positions"]) == len(body["joint_names"])

    def test_step_valence_out_of_range_422(self):
        r = client.post("/step", json={
            "emotion": {
                "valence": 2.0,   # invalid
                "dominance": 0.0,
                "novelty": 0.0,
                "social_orientation": 0.0,
                "temporal_focus": 0.0,
            }
        })
        assert r.status_code == 422


class TestWaveSnapshot:
    def test_waves_200(self):
        r = client.get("/waves")
        assert r.status_code == 200

    def test_waves_fields(self):
        r = client.get("/waves")
        body = r.json()
        assert "snapshot" in body
        assert "active_waves" in body


class TestReset:
    def test_reset_204_or_200(self):
        r = client.delete("/reset")
        assert r.status_code in (200, 204)

    def test_after_reset_zero_waves(self):
        client.post("/inject", json={"text": "hello"})
        client.delete("/reset")
        r = client.get("/waves")
        assert r.json()["active_waves"] == 0
