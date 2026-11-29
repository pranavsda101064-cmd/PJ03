"""Thread safe queue of dashboard actions requested by the agent."""

from __future__ import annotations

import threading
import time
from collections import deque

from common.schemas import UiAction


class ActionBus:
    """Collect UI actions until the dashboard polls for them."""

    def __init__(self, max_items: int = 100) -> None:
        self._actions: deque[UiAction] = deque(maxlen=max_items)
        self._lock = threading.Lock()

    def publish(self, action_type: str, payload: dict | None = None) -> UiAction:
        """Add one action to the queue."""
        action = UiAction(type=action_type, payload=dict(payload or {}), created_ts=time.time())
        with self._lock:
            self._actions.append(action)
        return action

    def pending(self) -> list[UiAction]:
        """Return pending actions without clearing them."""
        with self._lock:
            return list(self._actions)

    def drain(self) -> list[UiAction]:
        """Return and clear all pending actions."""
        with self._lock:
            items = list(self._actions)
            self._actions.clear()
        return items

    def clear(self) -> None:
        """Drop all pending actions."""
        with self._lock:
            self._actions.clear()
