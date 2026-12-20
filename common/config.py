"""Typed loaders for the YAML configuration files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from common.runtime import selected_profile

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
PROFILE_DIR = CONFIG_DIR / "profiles"


class Endpoint(BaseModel):
    """Host and port for one node."""

    host: str
    port: int


class NetworkConfig(BaseModel):
    """Network topology and shared auth token."""

    perception: Endpoint
    brain: Endpoint
    voice: Endpoint = Field(default_factory=lambda: Endpoint(host="0.0.0.0", port=8003))
    dashboard: Endpoint = Field(default_factory=lambda: Endpoint(host="127.0.0.1", port=8501))
    jetson_url: str
    brain_url: str | None = None
    voice_url: str | None = None
    auth_token: str
    jetson_candidates: list[str] = Field(
        default_factory=lambda: [
            "http://192.168.55.1:8001",
            "http://pj03-jetson.local:8001",
        ]
    )

    @model_validator(mode="after")
    def _fill_service_urls(self) -> "NetworkConfig":
        """Derive missing service URLs from their bind endpoints."""
        if not self.brain_url:
            host = self.brain.host if self.brain.host not in {"0.0.0.0", ""} else "127.0.0.1"
            self.brain_url = f"http://{host}:{self.brain.port}"
        if not self.voice_url:
            host = self.voice.host if self.voice.host not in {"0.0.0.0", ""} else "127.0.0.1"
            self.voice_url = f"http://{host}:{self.voice.port}"
        return self


class CameraConfig(BaseModel):
    """Camera source selection and timing."""

    type: Literal["auto", "rtsp", "mjpeg", "file", "webcam"] = "auto"
    url: str | None = None
    file: str | None = None
    index: int = -1
    probe_max: int = 8
    backend: str = "auto"
    pipeline: str | None = None
    target_fps: int = 15
    reconnect_s: float = 2.0
    blur_threshold: float = 60.0
    blur_downscale: int = 320


class DetectorConfig(BaseModel):
    """Object detector settings and optional open-vocabulary mode."""

    mode: Literal["coco", "custom", "world", "yoloe"] = "coco"
    weights: str = "yolo11n.pt"
    world_weights: str = "yolov8s-worldv2.pt"
    yoloe_weights: str = "yoloe-11s-seg.pt"
    prompts: list[str] = Field(default_factory=list)
    imgsz: int = 640
    conf: float = 0.35
    classes: list[str] = Field(default_factory=list)
    device: str = "auto"


class TrackerConfig(BaseModel):
    """Tracker selection and matching thresholds."""

    type: str = "bytetrack"
    match_iou: float = 0.3
    max_age: int = 30


class FaceConfig(BaseModel):
    """Admin face match settings."""

    enabled: bool = True
    yunet_model: str
    sface_model: str
    check_every_n_frames: int = 5
    consecutive_matches: int = 3
    threshold: float = 0.363


class PoseConfig(BaseModel):
    """Pose backend, throttling, and classification thresholds."""

    enabled: bool = True
    backend: str = "mediapipe"
    max_hz: float = 5.0
    model_path: str = "models/pose_landmarker_lite.task"
    yolo_weights: str = "yolo11n-pose.pt"
    yolo_imgsz: int = 640
    yolo_device: str = "cpu"
    min_confidence: float = 0.4
    min_visibility: float = 0.5
    sit_knee_angle: float = 120.0
    raise_margin: float = 0.05
    walk_speed: float = 0.08
    wave_min_oscillations: int = 2
    gesture_window_s: float = 1.5


class EventsConfig(BaseModel):
    """Event debouncing, evidence, and clip settings."""

    debounce_frames: int = 5
    evidence_dir: str = "data/evidence"
    clip_seconds: int = 10
    save_clips: bool = True
    clip_fps: float = 15.0
    clip_max_side: int = 640
    important_events: list[str] = Field(
        default_factory=lambda: ["person_enter", "admin_seen", "unknown_person", "loud_sound"]
    )


class BehaviourConfig(BaseModel):
    """Track kinematics, grouping, and interaction settings."""

    enabled: bool = True
    window_s: float = 2.0
    stationary_speed: float = 0.01
    running_speed: float = 0.12
    group_distance: float = 0.18
    interaction_distance: float = 0.12
    min_track_frames: int = 5


class JobsConfig(BaseModel):
    """Offline media analysis job settings."""

    enabled: bool = True
    directory: str = "data/jobs"
    analysis_fps: float = 5.0
    max_side: int = 960
    jpeg_quality: int = 85
    keep_days: int = 7


class ClassifierConfig(BaseModel):
    """Species classifier settings for detector crops."""

    enabled: bool = False
    weights: str = "models/classifier_animals92.pt"
    imgsz: int = 224
    device: str = "cpu"
    min_conf: float = 0.35
    every_n_frames: int = 10
    target_labels: list[str] = Field(
        default_factory=lambda: [
            "elephant",
            "cow",
            "dog",
            "cat",
            "bear",
            "zebra",
            "giraffe",
            "horse",
            "sheep",
            "tiger",
            "lion",
            "deer",
        ]
    )


class DepthConfig(BaseModel):
    """Depth estimation settings."""

    enabled: bool = False
    backend: Literal["heuristic", "depth_anything_v2"] = "heuristic"
    every_n_frames: int = 3
    model_path: str | None = None
    device: str = "cpu"


class RailwayConfigRef(BaseModel):
    """Railway safety layer settings."""

    enabled: bool = False
    config_path: str = "configs/railway.yaml"
    name: str = "Elephant Crossing"


class PerceptionConfig(BaseModel):
    """Full perception node configuration."""

    camera: CameraConfig
    detector: DetectorConfig
    tracker: TrackerConfig
    face: FaceConfig
    pose: PoseConfig
    zones: dict[str, list[list[float]]] = Field(default_factory=dict)
    events: EventsConfig
    behaviour: BehaviourConfig = Field(default_factory=BehaviourConfig)
    jobs: JobsConfig = Field(default_factory=JobsConfig)
    classifier: ClassifierConfig = Field(default_factory=ClassifierConfig)
    depth: DepthConfig = Field(default_factory=DepthConfig)
    railway: RailwayConfigRef = Field(default_factory=RailwayConfigRef)


class LLMConfig(BaseModel):
    """Language model backend settings with separate task and vision roles."""

    backend: str = "ollama"
    host: str
    llama_cpp_host: str = "http://127.0.0.1:8080"
    text_model: str
    task_model: str = "qwen3:4b-instruct-2507-q4_K_M"
    vision_model: str
    deep_vision_model: str = "qwen3-vl:8b-instruct"
    keep_alive: int = 0
    vram_budget_gb: float = 3.6
    timeout_s: float = 180.0
    system_prompt: str = "brain/prompts/system.md"
    max_tokens: int = 256
    task_max_tokens: int = 256
    vision_max_tokens: int = 256
    temperature: float = 0.3
    vision_temperature: float = 0.1
    num_ctx: int = 4096
    vision_num_ctx: int = 8192
    deep_vision_num_ctx: int = 8192
    deep_vision_max_tokens: int = 256
    text_num_gpu: int | None = None
    task_num_gpu: int | None = 0
    vision_num_gpu: int | None = None
    deep_vision_num_gpu: int | None = 20
    task_keep_alive: int = 60
    vision_keep_alive: int = 0
    deep_vision_keep_alive: int = 0
    task_coexist_with_vision: bool = False


class VisionConfig(BaseModel):
    """Vision question answering settings."""

    max_side: int = 640
    cache_s: float = 5.0
    jpeg_quality: int = 85
    temporal_max_frames: int = 4
    temporal_panel_side: int = 256


class STTConfig(BaseModel):
    """Speech to text, VAD, and YAMNet settings."""

    model: str = "small"
    compute_type: str = "int8"
    device: str = "cpu"
    vad: str = "silero"
    mode: str = "push_to_talk"
    language: str = "en"
    beam_size: int = 1
    vad_threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 300
    max_utterance_s: float = 15.0
    wake_phrase: str | None = None
    yamnet_model: str = "models/yamnet.tflite"
    yamnet_labels: str = "models/yamnet_class_map.csv"
    yamnet_min_score: float = 0.1
    loud_rms: float = 0.05
    loud_peak: float = 0.6
    sound_map: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "door_knock": ["knock", "door"],
            "alarm": ["alarm", "smoke detector", "beep"],
            "glass": ["glass", "shatter"],
            "dog_bark": ["dog", "bark", "howl"],
            "siren": ["siren", "police car", "ambulance", "fire engine"],
        }
    )


class TTSConfig(BaseModel):
    """Text to speech settings."""

    engine: str = "kokoro-onnx"
    voice: str = "af_heart"
    speed: float = 1.0
    sample_rate: int = 24000
    model_path: str = "models/kokoro-v1.0.onnx"
    voices_path: str = "models/voices-v1.0.bin"
    lang: str = "en-us"
    queue_max: int = 8


class AudioConfig(BaseModel):
    """Audio device selection and capture format."""

    input_device: str | int = "default"
    output_device: str | int = "default"
    sample_rate: int = 16000
    chunk_ms: int = 32
    input_gain: float = 1.0


class AgentConfig(BaseModel):
    """Tool calling limits."""

    max_tool_calls: int = 3


class AdminConfig(BaseModel):
    """Admin gate settings for sensitive tools."""

    max_state_age_s: float = 2.0
    sensitive_tools: list[str] = Field(
        default_factory=lambda: [
            "set_zone",
            "delete_memory",
            "change_config",
            "show_evidence",
            "expose_evidence",
        ]
    )


class BrainConfig(BaseModel):
    """Full brain node configuration."""

    llm: LLMConfig
    vision: VisionConfig
    stt: STTConfig
    tts: TTSConfig
    audio: AudioConfig
    agent: AgentConfig
    admin: AdminConfig = Field(default_factory=AdminConfig)


class EmbedConfig(BaseModel):
    """Embedding model settings."""

    model: str
    device: str = "cpu"
    dim: int = 384


class IndexConfig(BaseModel):
    """Vector index settings."""

    path: str
    type: str = "flat_ip"


class SQLiteConfig(BaseModel):
    """Metadata database settings."""

    path: str


class RetentionConfig(BaseModel):
    """Memory retention limits."""

    days: int = 30
    max_items: int = 100000


class MemoryConfig(BaseModel):
    """Full memory configuration."""

    embed: EmbedConfig
    index: IndexConfig
    sqlite: SQLiteConfig
    retention: RetentionConfig


class AirLLMConfig(BaseModel):
    """AirLLM deep vision service configuration."""

    host: str = "127.0.0.1"
    port: int = 8010
    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    model_path: str = "D:/HuggingFace/Qwen3-VL-8B-Instruct"
    shards_path: str = "D:/airllm-shards/qwen3-vl-8b"
    compression: Literal["4bit", "8bit"] | None = None
    max_seq_len: int = 4096
    max_new_tokens: int = 64
    max_image_side: int = 512
    clean_memory_per_layer: bool = False
    unload_ollama: bool = True
    unload_after: bool = True
    timeout_s: float = 900.0


class DatasetConfig(BaseModel):
    """Dataset preparation settings."""

    root: str = "data/datasets"
    yaml: str = "data/datasets/humans_animals/data.yaml"
    classes: list[str] = Field(default_factory=list)
    sources: dict[str, Any] = Field(default_factory=dict)
    max_images_per_class: int = 4000
    val_fraction: float = 0.15
    test_fraction: float = 0.05


class TrainDetectorConfig(BaseModel):
    """YOLO fine-tuning settings."""

    base_weights: str = "yolo11n.pt"
    imgsz: int = 640
    epochs: int = 50
    batch: int = 4
    device: str | int = 0
    freeze: int = 10
    patience: int = 10
    workers: int = 2
    amp: bool = True
    project: str = "runs/detect"
    name: str = "humans_animals"
    export_onnx: bool = True
    export_imgsz: int = 640


class VlmTrainConfig(BaseModel):
    """Optional VLM LoRA settings, disabled by default on 4 GB."""

    enabled: bool = False
    base_model: str = "Qwen/Qwen3-VL-2B-Instruct"
    output_dir: str = "data/training/vlm_lora"
    epochs: int = 1
    batch: int = 1
    learning_rate: float = 0.0002
    max_samples: int = 2000


class TrainingConfig(BaseModel):
    """Full dataset and training configuration."""

    dataset: DatasetConfig
    detector: TrainDetectorConfig
    vlm: VlmTrainConfig = Field(default_factory=VlmTrainConfig)


class ServiceConfig(BaseModel):
    """One supervised service command and health URL."""

    name: str
    command: list[str]
    health_url: str | None = None


class HealthConfig(BaseModel):
    """Health check cadence and thresholds."""

    interval_s: float = 3.0
    timeout_s: float = 2.0
    unhealthy_threshold: int = 3


class RestartConfig(BaseModel):
    """Restart backoff and startup grace settings."""

    backoff_s: float = 1.0
    max_backoff_s: float = 15.0
    startup_grace_s: float = 30.0


class OrchestratorConfig(BaseModel):
    """Role to service mapping and supervision policy."""

    roles: dict[str, list[ServiceConfig]]
    health: HealthConfig = Field(default_factory=HealthConfig)
    restart: RestartConfig = Field(default_factory=RestartConfig)
    shutdown_timeout_s: float = 5.0


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and require a mapping at the root."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    return data


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge an overlay mapping into a base mapping."""
    result = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _profile(profile: str | None = None) -> str:
    """Return the active profile name."""
    return selected_profile(profile)


def _load_section(
    file_name: str,
    section: str,
    path: str | Path | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Load a base config and merge the matching profile section."""
    data = load_yaml(path or CONFIG_DIR / file_name)
    profile_name = _profile(profile)
    overlay_path = PROFILE_DIR / f"{profile_name}.yaml"
    if overlay_path.is_file():
        overlay = load_yaml(overlay_path).get(section)
        if isinstance(overlay, dict):
            data = deep_merge(data, overlay)
    if section == "network":
        for key, env_name in (
            ("jetson_url", "PJ03_JETSON_URL"),
            ("brain_url", "PJ03_BRAIN_URL"),
            ("voice_url", "PJ03_VOICE_URL"),
            ("auth_token", "PJ03_AUTH_TOKEN"),
        ):
            override = os.environ.get(env_name)
            if override:
                data[key] = override
    return data


def load_network(path: str | Path | None = None, profile: str | None = None) -> NetworkConfig:
    """Load and validate network.yaml with profile overrides."""
    return NetworkConfig.model_validate(
        _load_section("network.yaml", "network", path=path, profile=profile)
    )


def load_perception(path: str | Path | None = None, profile: str | None = None) -> PerceptionConfig:
    """Load and validate perception.yaml with profile overrides."""
    return PerceptionConfig.model_validate(
        _load_section("perception.yaml", "perception", path=path, profile=profile)
    )


def load_brain(path: str | Path | None = None, profile: str | None = None) -> BrainConfig:
    """Load and validate brain.yaml with profile overrides."""
    return BrainConfig.model_validate(
        _load_section("brain.yaml", "brain", path=path, profile=profile)
    )


def load_memory(path: str | Path | None = None) -> MemoryConfig:
    """Load and validate memory.yaml."""
    return MemoryConfig.model_validate(load_yaml(path or CONFIG_DIR / "memory.yaml"))


def load_airllm(path: str | Path | None = None) -> AirLLMConfig:
    """Load and validate airllm.yaml."""
    return AirLLMConfig.model_validate(load_yaml(path or CONFIG_DIR / "airllm.yaml"))


def load_orchestrator(path: str | Path | None = None, profile: str | None = None) -> OrchestratorConfig:
    """Load and validate orchestrator.yaml with profile overrides."""
    return OrchestratorConfig.model_validate(
        _load_section("orchestrator.yaml", "orchestrator", path=path, profile=profile)
    )


def load_training(path: str | Path | None = None) -> TrainingConfig:
    """Load and validate training.yaml."""
    return TrainingConfig.model_validate(load_yaml(path or CONFIG_DIR / "training.yaml"))
