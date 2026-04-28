"""
emoecho.api.schemas
~~~~~~~~~~~~~~~~~~~
Pydantic v2 models for the EmoEcho REST / WebSocket API.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class EmotionVectorModel(BaseModel):
    valence:            float = Field(..., ge=-1.0, le=1.0)
    dominance:          float = Field(..., ge=-1.0, le=1.0)
    novelty:            float = Field(..., ge= 0.0, le=1.0)
    social_orientation: float = Field(..., ge=-1.0, le=1.0)
    temporal_focus:     float = Field(..., ge=-1.0, le=1.0)


class InjectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000,
                      description="Natural language utterance to process.")


class InjectResponse(BaseModel):
    text:          str
    state:         EmotionVectorModel
    active_waves:  int
    sim_time:      float


class StepRequest(BaseModel):
    emotion: EmotionVectorModel


class StepResponse(BaseModel):
    joint_positions: list[float]
    joint_names:     list[str]
    feasible:        bool
    violation_count: int
    feasibility_rate: float


class HealthResponse(BaseModel):
    status:       str
    active_waves: int
    tick_count:   int
    uptime_s:     float


class WaveSnapshotResponse(BaseModel):
    snapshot:     dict
    active_waves: int
    sim_time:     float
