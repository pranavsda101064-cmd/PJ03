"""Admin gate: sensitive tools require a fresh admin-present state."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from common.config import AdminConfig

LOGGER = logging.getLogger(__name__)


@dataclass
class GateDecision:
    """One logged gate decision."""

    tool: str
    allowed: bool
    reason: str
    age_s: float | None = None


class AdminGate:
    """Allows sensitive tools only when a fresh state shows the admin present."""

    def __init__(
        self,
        cfg: AdminConfig,
        state_provider: Callable[[], dict[str, Any]] | Any,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = cfg
        if hasattr(state_provider, "state"):
            self._provider = state_provider.state
        else:
            self._provider = state_provider
        self.clock = clock
        self.decisions: list[GateDecision] = []

    @property
    def sensitive_tools(self) -> set[str]:
        """Configured sensitive tool names."""
        return set(self.cfg.sensitive_tools)

    def is_sensitive(self, tool: str) -> bool:
        """Whether a tool needs admin presence."""
        return tool in self.sensitive_tools

    def _record(self, tool: str, allowed: bool, reason: str, age: float | None) -> tuple[bool, str]:
        decision = GateDecision(tool=tool, allowed=allowed, reason=reason, age_s=age)
        self.decisions.append(decision)
        LOGGER.info(
            "admin_gate tool=%s allowed=%s reason=%s age_s=%s",
            tool,
            allowed,
            reason,
            None if age is None else round(age, 3),
        )
        return allowed, reason

    def allow(self, tool: str) -> tuple[bool, str]:
        """Return whether a tool may run and the reason."""
        if not self.is_sensitive(tool):
            return True, "not a sensitive tool"
        try:
            state = self._provider()
        except Exception:
            LOGGER.exception("admin gate state fetch failed")
            return self._record(tool, False, "state unavailable, denying by default", None)
        if not isinstance(state, dict):
            return self._record(tool, False, "invalid state, denying by default", None)
        ts = float(state.get("ts", 0.0) or 0.0)
        age = self.clock() - ts
        if age > self.cfg.max_state_age_s:
            return self._record(tool, False, f"state is stale ({age:.1f} s), face feed may be down", age)
        if not state.get("admin_present"):
            return self._record(tool, False, "admin is not present", age)
        persons = [track for track in state.get("tracks", []) if track.get("label") == "person"]
        if not persons:
            return self._record(tool, False, "no person in front of the camera", age)
        return self._record(tool, True, "admin present in fresh state", age)


def create_admin_gate(cfg: AdminConfig, state_provider: Any) -> AdminGate:
    """Build an AdminGate from config."""
    return AdminGate(cfg, state_provider)
