"""Tests for the orchestrator supervisor."""

from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

import psutil
import pytest

from common.config import HealthConfig, OrchestratorConfig, RestartConfig, ServiceConfig, load_orchestrator
from orchestrator.run import Supervisor

HELPER = Path(__file__).resolve().parent / "helpers" / "service_child.py"


def free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def make_config(specs: list[ServiceConfig]) -> OrchestratorConfig:
    return OrchestratorConfig(
        roles={"test": specs},
        health=HealthConfig(interval_s=0.05, timeout_s=0.5, unhealthy_threshold=2),
        restart=RestartConfig(backoff_s=0.05, max_backoff_s=0.2, startup_grace_s=0.0),
        shutdown_timeout_s=2.0,
    )


def make_spec(pid_file: Path, unhealthy_after: float = 0.0) -> tuple[ServiceConfig, int]:
    port = free_port()
    command = [str(HELPER), "--port", str(port), "--pid-file", str(pid_file)]
    if unhealthy_after:
        command += ["--unhealthy-after", str(unhealthy_after)]
    spec = ServiceConfig(name="svc", command=command, health_url=f"http://127.0.0.1:{port}/health")
    return spec, port


def current_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def wait_for(supervisor: Supervisor, predicate, timeout: float = 12.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        supervisor.tick()
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_load_orchestrator_roles():
    cfg = load_orchestrator()
    assert {"perception", "brain", "voice", "jetson", "brain-node", "all", "laptop"} <= set(cfg.roles)
    assert cfg.roles["perception"][0].command == ["-m", "perception.main"]
    assert cfg.roles["brain"][0].command == ["-m", "brain.main", "--no-audio"]
    assert cfg.roles["voice"][0].command == ["-m", "brain.voice_node"]
    assert len(cfg.roles["all"]) == 4
    assert len(cfg.roles["laptop"]) == 4
    names = {service.name for service in cfg.roles["laptop"]}
    assert names == {"perception", "brain", "voice", "dashboard"}
    assert len(cfg.roles["jetson"]) == 2
    assert {service.name for service in cfg.roles["brain-node"]} == {"voice", "dashboard"}
    dashboard = next(service for service in cfg.roles["laptop"] if service.name == "dashboard")
    assert dashboard.command == ["-m", "dashboard.server"]
    assert dashboard.health_url == "http://127.0.0.1:8501/health"


def test_backoff_is_capped():
    cfg = OrchestratorConfig(
        roles={"test": []},
        health=HealthConfig(),
        restart=RestartConfig(backoff_s=1.0, max_backoff_s=5.0),
    )
    supervisor = Supervisor([], cfg)
    assert supervisor._backoff(1) == 1.0
    assert supervisor._backoff(2) == 2.0
    assert supervisor._backoff(3) == 4.0
    assert supervisor._backoff(4) == 5.0


def test_service_starts_and_becomes_healthy(tmp_path):
    spec, _ = make_spec(tmp_path / "child.pid")
    supervisor = Supervisor([spec], make_config([spec]))
    supervisor.start_all()
    try:
        assert wait_for(supervisor, lambda: (tmp_path / "child.pid").is_file() and supervisor.states["svc"].healthy)
    finally:
        supervisor.shutdown()


def test_service_restart_after_kill(tmp_path):
    pid_file = tmp_path / "child.pid"
    spec, _ = make_spec(pid_file)
    supervisor = Supervisor([spec], make_config([spec]))
    supervisor.start_all()
    try:
        assert wait_for(supervisor, lambda: pid_file.is_file() and supervisor.states["svc"].healthy)
        old_pid = current_pid(pid_file)
        assert old_pid is not None
        psutil.Process(old_pid).kill()
        assert wait_for(
            supervisor,
            lambda: supervisor.states["svc"].restarts >= 1
            and supervisor.states["svc"].healthy
            and current_pid(pid_file) not in (None, old_pid),
        )
        assert supervisor.states["svc"].restarts >= 1
    finally:
        supervisor.shutdown()


def test_service_restart_after_health_loss(tmp_path):
    pid_file = tmp_path / "child.pid"
    spec, _ = make_spec(pid_file, unhealthy_after=0.4)
    supervisor = Supervisor([spec], make_config([spec]))
    supervisor.start_all()
    try:
        assert wait_for(supervisor, lambda: pid_file.is_file() and supervisor.states["svc"].healthy)
        assert wait_for(supervisor, lambda: supervisor.states["svc"].restarts >= 1)
    finally:
        supervisor.shutdown()


def test_startup_grace_defers_unhealthy_restart(tmp_path):
    pid_file = tmp_path / "child.pid"
    spec, _ = make_spec(pid_file, unhealthy_after=0.2)
    cfg = make_config([spec])
    cfg.restart.startup_grace_s = 2.0
    supervisor = Supervisor([spec], cfg)
    supervisor.start_all()
    try:
        deadline = time.time() + 1.2
        while time.time() < deadline:
            supervisor.tick()
            time.sleep(0.02)
        assert supervisor.states["svc"].restarts == 0
    finally:
        supervisor.shutdown()


def test_shutdown_terminates_service(tmp_path):
    pid_file = tmp_path / "child.pid"
    spec, _ = make_spec(pid_file)
    supervisor = Supervisor([spec], make_config([spec]))
    supervisor.start_all()
    assert wait_for(supervisor, lambda: pid_file.is_file() and supervisor.states["svc"].healthy)
    process = supervisor.states["svc"].process
    supervisor.shutdown()
    assert process is not None
    assert process.poll() is not None
