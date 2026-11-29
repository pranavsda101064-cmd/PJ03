"""Tests for the scene report builder."""

from __future__ import annotations

from common.schemas import Event, SceneReport, Track, ZoneSummary
from perception.scene import SceneGraph

FRAME = (100, 100, 3)


def make_track(
    track_id: int,
    label: str,
    x: float,
    zone: str | None = None,
    behaviour: str | None = None,
    speed: float = 0.0,
) -> Track:
    return Track(
        track_id=track_id,
        label=label,
        conf=0.9,
        box=[float(x), 40.0, float(x + 10), 60.0],
        zone=zone,
        behaviour=behaviour,
        speed=speed,
    )


def test_scene_report_shape_and_roundtrip():
    graph = SceneGraph(report_id="scene-1", media_path="clip.mp4", kind="video")
    for index in range(5):
        behaviour = "walking" if index < 3 else "stationary"
        tracks = [
            make_track(
                1,
                "person",
                10.0 + index * 5,
                zone="door" if index >= 2 else None,
                behaviour=behaviour,
                speed=0.1 if index < 3 else 0.0,
            )
        ]
        graph.observe(tracks, float(index), FRAME)
    event = Event(id="evt-1", ts=2.0, type="object_enter_zone", track_id=1, label="person", zone="door")
    graph.add_events([event, event])
    graph.add_zones({"door": ZoneSummary(count=1, labels=["person"])})
    graph.set_summary("One person walked through the door.")

    report = graph.build(metadata={"source": "test"}, duration_s=None, fps=None)

    assert report.id == "scene-1"
    assert report.kind == "video"
    assert report.media_path == "clip.mp4"
    assert report.frames == 5
    assert report.started_ts == 0.0
    assert report.finished_ts == 4.0
    assert report.duration_s == 4.0
    assert report.fps == 1.25
    assert report.summary == "One person walked through the door."
    assert report.metadata == {"source": "test"}
    assert len(report.objects) == 1
    obj = report.objects[0]
    assert obj.track_id == 1
    assert obj.label == "person"
    assert obj.zones == ["door"]
    assert obj.behaviour == "stationary"
    assert obj.frames == 5
    assert obj.max_speed == 0.1
    assert obj.path
    assert len(report.events) == 1
    assert report.events[0].id == "evt-1"
    assert report.zones["door"].count == 1
    assert {segment.behaviour for segment in report.segments} == {"walking", "stationary"}

    restored = SceneReport.model_validate_json(report.model_dump_json())
    assert restored == report


def test_scene_accepts_label_lists_and_metadata_override():
    graph = SceneGraph(report_id="scene-2", kind="image")
    graph.observe([make_track(2, "dog", 20.0, zone="yard")], 10.0, FRAME)
    graph.add_zones({"yard": ["dog", "dog"]})
    report = graph.build(duration_s=2.0, fps=10.0)
    assert report.kind == "image"
    assert report.duration_s == 2.0
    assert report.fps == 10.0
    assert report.zones["yard"].count == 2
    assert report.objects[0].zones == ["yard"]


def test_scene_path_is_bounded():
    graph = SceneGraph(report_id="scene-3", media_path="long.mp4")
    for index in range(1200):
        graph.observe([make_track(1, "person", float(index % 90))], float(index), FRAME)
    report = graph.build()
    assert len(report.objects[0].path) <= 400
    assert report.frames == 1200
