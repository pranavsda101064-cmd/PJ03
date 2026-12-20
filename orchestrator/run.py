"""Supervise the perception and brain services with health checks and restarts."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from common.config import NetworkConfig, OrchestratorConfig, ServiceConfig, load_network, load_orchestrator
from common.logging_setup import configure_logging
from common.runtime import detect_runtime

REPO_ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger("orchestrator")


@dataclass
class ServiceState:
    """Runtime state for one supervised service."""

    spec: ServiceConfig
    process: Any = None
    failures: int = 0
    restarts: int = 0
    next_start: float = 0.0
    unhealthy_count: int = 0
    healthy: bool = False
    started_at: float = 0.0


class Supervisor:
    """Runs services, health checks them, and restarts with backoff."""

    def __init__(
        self,
        specs: list[ServiceConfig],
        cfg: OrchestratorConfig,
        token: str = "",
        spawn: Callable[[ServiceConfig], Any] | None = None,
        health: Callable[[str], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.specs = list(specs)
        self.cfg = cfg
        self.token = token
        self._spawn = spawn if spawn is not None else self._default_spawn
        self._health = health if health is not None else self._default_health
        self._clock = clock
        self.states = {spec.name: ServiceState(spec=spec) for spec in self.specs}

    @staticmethod
    def _default_spawn(spec: ServiceConfig) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, *spec.command], cwd=str(REPO_ROOT))

    def _default_health(self, url: str) -> bool:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            response = httpx.get(url, headers=headers, timeout=self.cfg.health.timeout_s)
            return response.status_code == 200
        except Exception:
            return False

    def _backoff(self, failures: int) -> float:
        delay = self.cfg.restart.backoff_s * (2 ** max(failures - 1, 0))
        return min(delay, self.cfg.restart.max_backoff_s)

    def _start(self, state: ServiceState) -> None:
        state.process = self._spawn(state.spec)
        state.started_at = self._clock()
        state.unhealthy_count = 0
        state.healthy = False
        LOGGER.info("started %s pid=%s", state.spec.name, getattr(state.process, "pid", None))

    def start_all(self) -> None:
        """Start every configured service."""
        for state in self.states.values():
            self._start(state)

    def _terminate(self, state: ServiceState) -> None:
        process = state.process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=self.cfg.shutdown_timeout_s)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=self.cfg.shutdown_timeout_s)
                except subprocess.TimeoutExpired:
                    pass

    def tick(self) -> None:
        """Run one supervision pass."""
        now = self._clock()
        for state in self.states.values():
            process = state.process
            if process is None:
                if now >= state.next_start:
                    self._start(state)
                continue
            code = process.poll()
            if code is not None:
                LOGGER.warning("service %s exited code=%s", state.spec.name, code)
                state.process = None
                state.healthy = False
                state.failures += 1
                state.restarts += 1
                state.next_start = now + self._backoff(state.failures)
                continue
            if state.spec.health_url:
                if self._health(state.spec.health_url):
                    state.healthy = True
                    state.unhealthy_count = 0
                    state.failures = 0
                else:
                    if now - state.started_at < self.cfg.restart.startup_grace_s:
                        state.healthy = False
                        state.unhealthy_count = 0
                        continue
                    state.healthy = False
                    state.unhealthy_count += 1
                    if state.unhealthy_count >= self.cfg.health.unhealthy_threshold:
                        LOGGER.warning("service %s unhealthy, restarting", state.spec.name)
                        self._terminate(state)
                        state.process = None
                        state.failures += 1
                        state.restarts += 1
                        state.next_start = now + self._backoff(state.failures)

    def shutdown(self) -> None:
        """Terminate all services."""
        for state in self.states.values():
            self._terminate(state)
            state.process = None

    def run(self, stop_event: threading.Event) -> None:
        """Supervision loop until stop_event is set."""
        while not stop_event.is_set():
            self.tick()
            stop_event.wait(self.cfg.health.interval_s)


def _reachable_jetson(network: NetworkConfig) -> str | None:
    """Return the first reachable Jetson perception URL."""
    headers = {"Authorization": f"Bearer {network.auth_token}"}
    candidates = [network.jetson_url, *network.jetson_candidates]
    seen: set[str] = set()
    for url in candidates:
        base = (url or "").rstrip("/")
        if not base or base in seen:
            continue
        seen.add(base)
        parsed = urlparse(base)
        if parsed.hostname in {"127.0.0.1", "localhost", "::1"}:
            continue
        try:
            response = httpx.get(base + "/health", headers=headers, timeout=2.0)
            if response.status_code == 200:
                return base
        except Exception:
            continue
    return None


def resolve_role(requested: str, network: NetworkConfig) -> str:
    """Resolve the auto role for Jetson or laptop."""
    if requested != "auto":
        return requested
    runtime = detect_runtime()
    if runtime.is_jetson:
        os.environ.setdefault("PJ03_PROFILE", "jetson")
        return "jetson"
    remote = _reachable_jetson(network)
    if remote:
        os.environ["PJ03_JETSON_URL"] = remote
        return "brain-node"
    return "laptop"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the orchestrator."""
    parser = argparse.ArgumentParser(description="Elephant Crossing orchestrator")
    parser.add_argument(
        "--role",
        required=True,
        help="auto, jetson, brain-node, perception, brain, all, or laptop",
    )
    parser.add_argument("--profile", default=None, help="config profile override")
    args = parser.parse_args(argv)
    if args.profile:
        os.environ["PJ03_PROFILE"] = args.profile

    configure_logging()
    cfg = load_orchestrator()
    network = load_network()
    role = resolve_role(args.role, network)
    if args.role == "auto":
        LOGGER.info("auto role resolved to %s", role)
    if role not in cfg.roles:
        print(f"unknown role {role}; choices: {', '.join(cfg.roles)}")
        return 2
    supervisor = Supervisor(cfg.roles[role], cfg, token=network.auth_token)
    stop = threading.Event()

    def _handle(signum, frame):
        LOGGER.info("received signal %s, shutting down", signum)
        stop.set()

    for signame in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, signame, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle)
            except (OSError, ValueError):
                pass

    supervisor.start_all()
    try:
        supervisor.run(stop)
    except KeyboardInterrupt:
        stop.set()
    finally:
        supervisor.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
