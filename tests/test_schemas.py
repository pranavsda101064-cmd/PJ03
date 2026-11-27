"""Round trip tests for the shared schemas."""

from __future__ import annotations

import pytest

from common.schemas import (
    Detection,
    Event,
    FaceResult,
    LLMReply,
    MemoryHit,
    PoseResult,
    State,
    ToolCall,
    Track,
    Transcript,
    ZoneSummary,
)


def _round_trip(model):
    payload = model.model_dump_json()
    return type(model).model_validate_json(payload)


@pytest.mark.parametrize(
    "model",
    [
        Detection(label="person", conf=0.91, box=[1.0, 2.0, 3.0, 4.0]),
        Track(track_id=7, label="person", conf=0.88, box=[5.0, 6.0, 7.0, 8.0], zone="door", age_frames=12),
        FaceResult(track_id=7, is_admin=True, score=0.72),
        PoseResult(track_id=7, posture="standing", gesture="wave"),
        Event(
            id="evt-1",
            ts=1700000000.0,
            type="person_enter",
            track_id=7,
            label="person",
            zone="front",
            detail={"conf": 0.91},
            evidence_path="data/evidence/evt-1.jpg",
        ),
        ZoneSummary(count=2, labels=["person", "cup"]),
        Transcript(text="what is on the table", start=0.2, end=1.4, language="en", confidence=0.95),
        ToolCall(name="get_scene_state", arguments={"verbose": True}),
        LLMReply(text="hello", tool_calls=[ToolCall(name="speak", arguments={"text": "hi"})], model="qwen2.5:3b"),
        MemoryHit(id="mem-1", text="keys are in the blue bag", score=0.81, meta={"type": "note"}),
    ],
)
def test_schema_round_trip(model):
    assert _round_trip(model) == model


def test_state_round_trip():
    state = State(
        ts=1700000000.0,
        fps=15.2,
        latency_ms=41.5,
        tracks=[
            Track(track_id=1, label="person", conf=0.9, box=[10.0, 10.0, 50.0, 120.0], zone="door"),
        ],
        admin_present=True,
        zones={"door": ZoneSummary(count=1, labels=["person"])},
        last_events=[
            Event(id="evt-2", ts=1700000001.0, type="admin_seen", track_id=1, label="person", zone="door"),
        ],
    )
    assert _round_trip(state) == state


def test_detection_box_length_is_validated():
    with pytest.raises(ValueError):
        Detection(label="person", conf=0.5, box=[1.0, 2.0, 3.0])
