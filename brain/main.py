"""Run the brain node: API, hearing, speaking, memory, and the agent."""

from __future__ import annotations

import argparse

import uvicorn

from brain.admin_gate import AdminGate
from brain.agent import Agent, PerceptionClient
from brain.api import create_app
from brain.hear import Hearing
from brain.llm import ModelManager
from brain.memory import FaissMemoryStore
from brain.speak import Speaker
from brain.ui_actions import ActionBus
from brain.video_qa import TemporalVisionQA
from brain.vision_qa import VisionQA
from common.config import load_brain, load_memory, load_network
from common.logging_setup import configure_logging


def main(argv: list[str] | None = None) -> int:
    """Start the brain node API."""
    parser = argparse.ArgumentParser(description="PJ03 brain node")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--no-audio", action="store_true", help="skip laptop mic and speaker services")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    configure_logging()
    brain = load_brain()
    memory_cfg = load_memory()
    network = load_network()
    host = args.host or network.brain.host
    port = args.port or network.brain.port

    manager = ModelManager(brain.llm)
    perception = PerceptionClient(network)
    vision = VisionQA(brain, network, manager=manager)
    temporal = TemporalVisionQA(brain, network, manager=manager, client=vision.client)
    memory = FaissMemoryStore(memory_cfg)
    hearing = None if args.no_audio else Hearing(brain.stt, brain.audio)
    speaker = None if args.no_audio else Speaker(brain.tts, hearing=hearing)
    gate = AdminGate(brain.admin, perception)
    actions = ActionBus()
    agent = Agent(
        brain,
        network=network,
        manager=manager,
        perception=perception,
        vision=vision,
        temporal_vision=temporal,
        memory=memory,
        speaker=speaker,
        gate=gate,
        actions=actions,
    )
    app = create_app(
        agent,
        manager=manager,
        perception=perception,
        memory=memory,
        hearing=hearing,
        token=network.auth_token,
        actions=actions,
        speaker=speaker,
        vision=vision,
    )
    try:
        uvicorn.run(app, host=host, port=port, log_level=args.log_level)
    finally:
        if speaker is not None:
            speaker.close()
        manager.close()
        memory.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
