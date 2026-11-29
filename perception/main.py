"""Run the perception node loop and API."""

from __future__ import annotations

import argparse

import uvicorn

from common.config import load_network, load_perception
from common.logging_setup import configure_logging
from perception.api import create_app
from perception.jobs import JobManager
from perception.pipeline import PerceptionPipeline


def main(argv: list[str] | None = None) -> int:
    """Start the perception loop and serve the API."""
    parser = argparse.ArgumentParser(description="PJ03 perception node")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    configure_logging()
    perception = load_perception()
    network = load_network()
    host = args.host or network.perception.host
    port = args.port or network.perception.port

    jobs = JobManager(perception.jobs, perception) if perception.jobs.enabled else None
    pipeline = PerceptionPipeline(perception, network, jobs=jobs)
    pipeline.start()
    app = create_app(pipeline, network.auth_token, jobs=jobs)
    try:
        uvicorn.run(app, host=host, port=port, log_level=args.log_level)
    finally:
        pipeline.stop()
        if jobs is not None:
            jobs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
