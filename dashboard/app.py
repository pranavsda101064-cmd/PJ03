"""Offline Streamlit dashboard for PJ03."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import httpx
import numpy as np
import streamlit as st

from common.config import load_network

BENCHMARKS = ROOT / "docs" / "benchmarks.json"
UPLOADS = ROOT / "data" / "uploads"


def local_time(ts: float | None) -> str:
    """Format a unix timestamp in local time."""
    if ts is None:
        return ""
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(ts)))
    except (TypeError, ValueError, OSError):
        return ""


def load_benchmarks(path: str | Path = BENCHMARKS) -> dict[str, Any] | None:
    """Load the benchmark report if it exists."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def fetch_json(
    url: str,
    token: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = 2.0,
) -> tuple[Any | None, str | None]:
    """GET JSON, returning data and an error string."""
    owns = client is None
    client = client if client is not None else httpx.Client(timeout=timeout)
    try:
        response = client.get(url, headers=_headers(token), timeout=timeout)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        return None, str(exc)
    finally:
        if owns:
            client.close()


def fetch_bytes(
    url: str,
    token: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = 3.0,
) -> bytes | None:
    """GET raw bytes such as a JPEG snapshot."""
    owns = client is None
    client = client if client is not None else httpx.Client(timeout=timeout)
    try:
        response = client.get(url, headers=_headers(token), timeout=timeout)
        response.raise_for_status()
        return response.content
    except Exception:
        return None
    finally:
        if owns:
            client.close()


def search_memory(
    brain_url: str,
    token: str | None,
    query: str,
    k: int = 5,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Search memories through the brain API."""
    url = f"{brain_url.rstrip('/')}/memory/search?q={quote(query)}&k={int(k)}"
    data, error = fetch_json(url, token, client=client)
    if error or data is None:
        return [], error
    return list(data.get("hits", [])), None


def _fourcc(code: str) -> int:
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


def save_upload(name: str, data: bytes, directory: str | Path = UPLOADS) -> Path:
    """Save uploaded bytes under a safe unique name."""
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe = Path(name).name or "upload"
    path = target_dir / f"{int(time.time() * 1000)}_{safe}"
    path.write_bytes(data)
    return path


def image_to_video(path: str | Path, seconds: int = 20, fps: int = 15, max_side: int = 1280) -> Path:
    """Turn a still image into a short looping video the camera can read."""
    source = Path(path)
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError("cannot read uploaded image")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > max_side:
        scale = max_side / longest
        image = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))))
    output = source.with_suffix(".mp4")
    writer = cv2.VideoWriter(str(output), _fourcc("mp4v"), float(fps), (image.shape[1], image.shape[0]))
    if not writer.isOpened():
        raise ValueError("cannot create video from image")
    for _ in range(max(1, int(seconds * fps))):
        writer.write(image)
    writer.release()
    return output


def prepare_media(name: str, data: bytes, directory: str | Path = UPLOADS) -> Path:
    """Save an upload and convert images to a short video."""
    path = save_upload(name, data, directory)
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        return image_to_video(path)
    return path


def get_source(
    perception_url: str,
    token: str | None,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Read the current camera source."""
    data, error = fetch_json(f"{perception_url.rstrip('/')}/source", token, client=client)
    if error or data is None:
        return None, error
    return data.get("source"), None


def set_source(
    perception_url: str,
    token: str | None,
    payload: dict[str, Any],
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Switch the camera source."""
    owns = client is None
    client = client if client is not None else httpx.Client(timeout=30.0)
    try:
        response = client.post(f"{perception_url.rstrip('/')}/source", headers=_headers(token), json=payload)
        response.raise_for_status()
        return response.json().get("source"), None
    except Exception as exc:
        return None, str(exc)
    finally:
        if owns:
            client.close()


def post_chat(
    brain_url: str,
    token: str | None,
    text: str,
    speak: bool = False,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Send one chat turn to the brain."""
    owns = client is None
    client = client if client is not None else httpx.Client(timeout=180.0)
    try:
        response = client.post(
            f"{brain_url.rstrip('/')}/chat",
            headers=_headers(token),
            json={"text": text, "speak": speak},
        )
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        return None, str(exc)
    finally:
        if owns:
            client.close()


def format_event_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten events for a table."""
    rows = []
    for event in events:
        rows.append(
            {
                "time": local_time(event.get("ts")),
                "type": event.get("type"),
                "label": event.get("label"),
                "zone": event.get("zone"),
                "track": event.get("track_id"),
                "evidence": Path(event.get("evidence_path") or "").name,
            }
        )
    return rows


def track_rows(state: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Flatten tracks for a table."""
    rows = []
    for track in (state or {}).get("tracks", []):
        rows.append(
            {
                "id": track.get("track_id"),
                "label": track.get("label"),
                "conf": round(float(track.get("conf", 0.0)), 2),
                "zone": track.get("zone"),
                "age": track.get("age_frames"),
            }
        )
    return rows


def zone_rows(state: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Flatten zone summaries for a table."""
    return [
        {"zone": name, "count": info.get("count"), "labels": ", ".join(info.get("labels", []))}
        for name, info in (state or {}).get("zones", {}).items()
    ]


def format_benchmark_metrics(data: dict[str, Any] | None) -> dict[str, Any]:
    """Pick headline benchmark numbers."""
    perception = (data or {}).get("perception", {}) or {}
    brain = (data or {}).get("brain", {}) or {}
    llm = brain.get("llm", {}) or {}
    stt = brain.get("stt", {}) or {}
    tts = brain.get("tts", {}) or {}
    end_to_end = brain.get("end_to_end", {}) or {}
    return {
        "detect_fps": (perception.get("detect", {}) or {}).get("fps"),
        "end_to_end_fps": (perception.get("end_to_end", {}) or {}).get("fps"),
        "ttft_s": llm.get("ttft_s"),
        "tokens_per_s": llm.get("tokens_per_s"),
        "stt_rtf": stt.get("real_time_factor"),
        "tts_rtf": tts.get("real_time_factor"),
        "vram_text_mb": brain.get("vram_text_mb"),
        "speech_to_audio_s": end_to_end.get("speech_end_to_audio_ready_s"),
    }


def health_header(perception_url: str, brain_url: str, token: str) -> None:
    """Show device health at the top of the page."""
    phealth, perr = fetch_json(f"{perception_url.rstrip('/')}/health", token)
    bhealth, berr = fetch_json(f"{brain_url.rstrip('/')}/health", token)
    cols = st.columns(5)
    if phealth:
        cols[0].metric("Perception", phealth.get("status", "?"))
        cols[1].metric("Camera FPS", phealth.get("camera", {}).get("fps"))
        cols[2].metric("Events", phealth.get("events"))
    else:
        cols[0].metric("Perception", "down")
        cols[1].metric("Camera FPS", "-")
        cols[2].metric("Events", "-")
    if bhealth:
        cols[3].metric("Brain", bhealth.get("status", "?"))
        cols[4].metric("Ollama", "up" if bhealth.get("ollama") else "down")
        st.caption(
            f"Jetson eyes: {'yes' if bhealth.get('jetson') else 'no'} | memory: {bhealth.get('memory_count')}"
        )
    else:
        cols[3].metric("Brain", "down")
        cols[4].metric("Ollama", "-")
    if perr:
        st.warning("Perception unreachable. The brain keeps working with no eyes.")
    if berr:
        st.warning("Brain unreachable.")


def live_panel(perception_url: str, token: str, annotated: bool) -> None:
    """Render the snapshot and current state."""
    base = perception_url.rstrip("/")
    image = fetch_bytes(f"{base}/snapshot?annotated={1 if annotated else 0}", token)
    state, error = fetch_json(f"{base}/state", token)
    left, right = st.columns([2, 1])
    with left:
        if image:
            st.image(image, caption="Live view", width="stretch")
            st.download_button(
                "Download annotated frame",
                image,
                file_name="annotated.jpg",
                mime="image/jpeg",
                key="download_annotated",
            )
        elif error:
            st.info("No snapshot. Perception may be offline.")
        else:
            st.info("Waiting for the first frame.")
    with right:
        if state:
            st.metric("FPS", state.get("fps", 0))
            st.metric("Latency ms", state.get("latency_ms", 0))
            st.metric("Tracks", len(state.get("tracks", [])))
            st.metric("Admin present", "yes" if state.get("admin_present") else "no")
        else:
            st.warning("State unavailable.")
    if state:
        st.subheader("Tracks")
        tracks = track_rows(state)
        if tracks:
            st.dataframe(tracks, hide_index=True, width="stretch")
        else:
            st.caption("No tracks.")
        st.subheader("Zones")
        zones = zone_rows(state)
        if zones:
            st.dataframe(zones, hide_index=True, width="stretch")
        else:
            st.caption("No zones configured.")


def events_panel(perception_url: str, token: str) -> None:
    """Render the event timeline with evidence thumbnails."""
    base = perception_url.rstrip("/")
    events, error = fetch_json(f"{base}/events?since=0&limit=20", token)
    if error:
        st.warning(f"Events unavailable: {error}")
        return
    if not events:
        st.info("No events yet.")
        return
    for event in reversed(events):
        name = Path(event.get("evidence_path") or "").name
        cols = st.columns([1, 3, 1])
        with cols[0]:
            if name:
                image = fetch_bytes(f"{base}/evidence/{name}", token, timeout=2.0)
                if image:
                    st.image(image, width=120)
                else:
                    st.caption("no image")
        with cols[1]:
            st.markdown(f"**{event.get('type')}**")
            st.caption(
                f"{local_time(event.get('ts'))} | label={event.get('label')} "
                f"zone={event.get('zone')} track={event.get('track_id')}"
            )
            if event.get("detail"):
                st.json(event["detail"], expanded=False)
        with cols[2]:
            if name:
                st.caption(name)


def memory_panel(brain_url: str, token: str) -> None:
    """Search memories by meaning."""
    with st.form("memory_search"):
        query = st.text_input("Search memories by meaning")
        k = st.slider("Results", 1, 10, 5)
        submitted = st.form_submit_button("Search")
    if submitted and query.strip():
        hits, error = search_memory(brain_url, token, query.strip(), k)
        if error:
            st.warning(f"Memory search failed: {error}")
            return
        if not hits:
            st.info("No matches.")
            return
        for hit in hits:
            st.markdown(f"**{float(hit.get('score', 0.0)):.2f}** {hit.get('text', '')}")
            meta = hit.get("meta") or {}
            st.caption(
                f"type={meta.get('type')} source={meta.get('source')} time={local_time(meta.get('ts'))}"
            )


def source_panel(perception_url: str, token: str) -> None:
    """Upload media or connect a live feed."""
    current, error = get_source(perception_url, token)
    st.subheader("Current source")
    if current:
        st.json(current)
    elif error:
        st.warning(f"Source unavailable: {error}")

    uploaded = st.file_uploader(
        "Upload an image or video",
        type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov", "mkv"],
    )
    if uploaded is not None and st.button("Use uploaded media"):
        try:
            path = prepare_media(uploaded.name, uploaded.getvalue())
        except Exception as exc:
            st.error(f"Could not prepare media: {exc}")
        else:
            source, switch_error = set_source(
                perception_url,
                token,
                {"type": "file", "path": str(path), "target_fps": 15},
            )
            if switch_error:
                st.error(f"Source switch failed: {switch_error}")
            else:
                st.success(f"Now using {path.name}")
                st.json(source)

    st.subheader("Live feed")
    stream_url = st.text_input("RTSP or MJPEG URL", key="live_feed_url")
    if st.button("Connect live feed") and stream_url.strip():
        stream_type = "rtsp" if stream_url.strip().lower().startswith("rtsp://") else "mjpeg"
        source, switch_error = set_source(
            perception_url,
            token,
            {"type": stream_type, "url": stream_url.strip()},
        )
        if switch_error:
            st.error(f"Source switch failed: {switch_error}")
        else:
            st.success(f"Connected {stream_type} feed")
            st.json(source)

    st.subheader("Presets")
    columns = st.columns(2)
    with columns[0]:
        if st.button("Use laptop sample"):
            sample = ROOT / "data" / "evidence" / "laptop_camera.mp4"
            if not sample.is_file():
                st.warning("Run python scripts/make_sample_video.py first.")
            else:
                source, switch_error = set_source(
                    perception_url, token, {"type": "file", "path": str(sample), "target_fps": 15}
                )
                if switch_error:
                    st.error(f"Source switch failed: {switch_error}")
                else:
                    st.success("Using the laptop sample clip")
                    st.json(source)
    with columns[1]:
        if st.button("Use webcam"):
            source, switch_error = set_source(perception_url, token, {"type": "webcam", "index": 0})
            if switch_error:
                st.error(f"Source switch failed: {switch_error}")
            else:
                st.success("Switched to webcam 0")
                st.json(source)


def chat_panel(brain_url: str, token: str, speak_replies: bool) -> None:
    """Chat with the assistant about the current media and follow up."""
    st.subheader("Chat")
    st.caption("Ask about the current view, events, or memory. Follow up questions keep context.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message.get("content", ""))
            tools = message.get("tools") or []
            if tools:
                st.caption("tools: " + ", ".join(tools))
    prompt = st.chat_input("Ask PJ03 something")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        reply, error = post_chat(brain_url, token, prompt, speak_replies)
        if error:
            st.error(f"Chat failed: {error}")
            return
        text = reply.get("reply", "")
        tools = reply.get("tools", [])
        st.session_state.chat_history.append({"role": "assistant", "content": text, "tools": tools})
        with st.chat_message("assistant"):
            st.markdown(text)
            if tools:
                st.caption("tools: " + ", ".join(tools))


def benchmarks_panel() -> None:
    """Show the latest measured benchmark numbers."""
    data = load_benchmarks()
    if data is None:
        st.info("No benchmarks yet. Run: python -m bench.benchmark")
        return
    metrics = format_benchmark_metrics(data)
    cols = st.columns(4)
    cols[0].metric("Detect FPS", metrics["detect_fps"])
    cols[1].metric("Perception FPS", metrics["end_to_end_fps"])
    cols[2].metric("LLM TTFT s", metrics["ttft_s"])
    cols[3].metric("Tokens per s", metrics["tokens_per_s"])
    cols = st.columns(4)
    cols[0].metric("STT RTF", metrics["stt_rtf"])
    cols[1].metric("TTS RTF", metrics["tts_rtf"])
    cols[2].metric("Text VRAM MB", metrics["vram_text_mb"])
    cols[3].metric("Speech to audio s", metrics["speech_to_audio_s"])
    st.caption(f"Measured {data.get('timestamp')}")
    st.subheader("Perception stages")
    stages = []
    for name in ("detect", "track", "face", "pose", "end_to_end"):
        stats = (data.get("perception") or {}).get(name) or {}
        stages.append({"stage": name, "fps": stats.get("fps"), "mean_ms": stats.get("mean_ms")})
    if stages:
        st.dataframe(stages, hide_index=True, width="stretch")
    st.subheader("Brain")
    brain = data.get("brain") or {}
    rows = [
        {"metric": "Text model", "value": str(brain.get("text_model"))},
        {"metric": "Vision model", "value": str(brain.get("vision_model"))},
        {"metric": "STT real time factor", "value": str((brain.get("stt") or {}).get("real_time_factor"))},
        {"metric": "TTS real time factor", "value": str((brain.get("tts") or {}).get("real_time_factor"))},
        {"metric": "Memory search ms", "value": str((brain.get("memory") or {}).get("search_mean_ms"))},
        {
            "metric": "Speech to audio ready s",
            "value": str((brain.get("end_to_end") or {}).get("speech_end_to_audio_ready_s")),
        },
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button(
        "Download benchmarks.json",
        json.dumps(data, indent=2),
        file_name="benchmarks.json",
        mime="application/json",
    )


def main() -> None:
    """Render the dashboard."""
    st.set_page_config(page_title="PJ03", layout="wide")
    network = load_network()
    with st.sidebar:
        st.title("PJ03")
        st.caption("Offline local dashboard")
        perception_url = st.text_input(
            "Perception URL", value=f"http://127.0.0.1:{network.perception.port}"
        )
        brain_url = st.text_input("Brain URL", value=f"http://127.0.0.1:{network.brain.port}")
        token = st.text_input("Auth token", value=network.auth_token, type="password")
        annotated = st.toggle("Annotated view", value=True)
        speak_replies = st.toggle("Speak chat replies", value=False)
        auto = st.toggle("Auto refresh", value=False)
        refresh = st.slider("Refresh seconds", 1, 10, 2, disabled=not auto)
        if st.button("Refresh now"):
            st.rerun()

    st.title("PJ03 local assistant")
    health_header(perception_url, brain_url, token)
    live_tab, chat_tab, source_tab, events_tab, memory_tab, bench_tab = st.tabs(
        ["Live", "Chat", "Source", "Events", "Memory", "Benchmarks"]
    )
    with live_tab:
        if auto and hasattr(st, "fragment"):
            st.fragment(run_every=refresh)(live_panel)(perception_url, token, annotated)
        else:
            live_panel(perception_url, token, annotated)
    with chat_tab:
        chat_panel(brain_url, token, speak_replies)
    with source_tab:
        source_panel(perception_url, token)
    with events_tab:
        events_panel(perception_url, token)
    with memory_tab:
        memory_panel(brain_url, token)
    with bench_tab:
        benchmarks_panel()
    st.caption("All assets are served locally. No CDN or cloud calls.")


if __name__ == "__main__":
    main()
