"""
emoecho.api.server
~~~~~~~~~~~~~~~~~~
FastAPI application — REST + WebSocket interface for EmoEcho.

Endpoints
---------
GET  /health                 → server + engine status
POST /inject                 → process utterance, return updated 5D state
POST /step                   → map emotion vector to joint targets (Genesis)
GET  /waves                  → current wave pool snapshot
DELETE /reset                → clear all waves
WS   /stream                 → real-time 30 Hz state broadcast

Run with:
    uvicorn emoecho.api.server:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from ..wave.engine import WaveEngine
from ..robot.genesis_bridge import GenesisBridge
from ..robot.pose_mlp import JOINT_NAMES
from .schemas import (
    InjectRequest, InjectResponse, EmotionVectorModel,
    StepRequest, StepResponse,
    HealthResponse, WaveSnapshotResponse,
)

logger = logging.getLogger(__name__)

# ── Shared state ──────────────────────────────────────────────────────────────
engine  = WaveEngine(tick_rate=30.0)
bridge  = GenesisBridge(use_mock=True)   # swap use_mock=False with real Genesis
_start  = time.time()
_ws_clients: list[WebSocket] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    bridge.setup()
    task = asyncio.create_task(_broadcast_loop())
    logger.info("EmoEcho API server started.")
    yield
    task.cancel()
    bridge  # no explicit teardown needed for mock


app = FastAPI(
    title="EmoEcho API",
    description=(
        "Wave-Based Affective Simulation for Humanoid Robots. "
        "Mallarapu & Bayat, Northeastern University 2026."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST endpoints ────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    """Server health and engine status."""
    state = engine.tick()
    return HealthResponse(
        status="ok",
        active_waves=state.active_waves,
        tick_count=engine._tick_count,
        uptime_s=round(time.time() - _start, 1),
    )


@app.post("/inject", response_model=InjectResponse, tags=["emotion"])
def inject(req: InjectRequest):
    """
    Process a natural language utterance.
    Spawns waves and returns the updated 5D emotion state.
    """
    t = engine.now()
    engine.inject(req.text, t=t)
    state = engine.tick(t=t)
    v = state.vector

    return InjectResponse(
        text=req.text,
        state=EmotionVectorModel(
            valence=float(v[0]),
            dominance=float(v[1]),
            novelty=float(v[2]),
            social_orientation=float(v[3]),
            temporal_focus=float(v[4]),
        ),
        active_waves=state.active_waves,
        sim_time=round(state.t, 3),
    )


@app.post("/step", response_model=StepResponse, tags=["robot"])
def step(req: StepRequest):
    """
    Map a 5D emotion vector to G1 joint targets via Genesis.
    Returns joint positions and feasibility information.
    """
    import numpy as np
    emotion = np.array([
        req.emotion.valence,
        req.emotion.dominance,
        req.emotion.novelty,
        req.emotion.social_orientation,
        req.emotion.temporal_focus,
    ])
    result = bridge.step(emotion)
    return StepResponse(
        joint_positions=result.joint_positions.tolist(),
        joint_names=JOINT_NAMES,
        feasible=result.feasible,
        violation_count=result.violation_count,
        feasibility_rate=round(bridge.feasibility_rate, 5),
    )


@app.get("/waves", response_model=WaveSnapshotResponse, tags=["emotion"])
def wave_snapshot():
    """Return the current wave pool (all alive waves per dimension)."""
    t = engine.now()
    return WaveSnapshotResponse(
        snapshot=engine.snapshot(t),
        active_waves=engine.active_wave_count(t),
        sim_time=round(t, 3),
    )


@app.delete("/reset", tags=["system"])
def reset():
    """Clear all active waves and reset the engine."""
    engine.reset()
    return {"status": "reset", "message": "All waves cleared."}


# ── WebSocket ─────────────────────────────────────────────────────────────────

@app.websocket("/stream")
async def ws_stream(ws: WebSocket):
    """
    Real-time 30 Hz emotion state broadcast.

    The client may send JSON messages of the form:
        {"type": "inject", "text": "I'm feeling curious"}
    to inject utterances during the stream.
    """
    await ws.accept()
    _ws_clients.append(ws)
    logger.info(f"WebSocket client connected (total={len(_ws_clients)})")

    try:
        while True:
            # Non-blocking receive (10 ms timeout)
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=0.010)
                msg = json.loads(raw)
                if msg.get("type") == "inject" and "text" in msg:
                    engine.inject(msg["text"])
            except (asyncio.TimeoutError, json.JSONDecodeError, KeyError):
                pass

            # Tick and broadcast
            state = engine.tick()
            await ws.send_json({
                "type":         "state_update",
                "t":            round(state.t, 3),
                "active_waves": state.active_waves,
                "vector": {
                    "valence":            round(float(state.vector[0]), 4),
                    "dominance":          round(float(state.vector[1]), 4),
                    "novelty":            round(float(state.vector[2]), 4),
                    "social_orientation": round(float(state.vector[3]), 4),
                    "temporal_focus":     round(float(state.vector[4]), 4),
                },
            })
            await asyncio.sleep(1.0 / 30.0)

    except WebSocketDisconnect:
        _ws_clients.remove(ws)
        logger.info(f"WebSocket client disconnected (total={len(_ws_clients)})")


async def _broadcast_loop():
    """Heartbeat: keep idle clients alive."""
    while True:
        await asyncio.sleep(5.0)
        dead = []
        for ws in list(_ws_clients):
            try:
                await ws.send_json({"type": "heartbeat", "t": round(time.time(), 1)})
            except Exception:
                dead.append(ws)
        for ws in dead:
            _ws_clients.remove(ws)


def main():
    import uvicorn
    print("\n  EmoEcho API  — Mallarapu & Bayat, Northeastern 2026")
    print("  http://localhost:8000")
    print("  http://localhost:8000/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()
