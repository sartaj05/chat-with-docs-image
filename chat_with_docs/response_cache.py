"""Bounded TTL cache for safe, workspace-scoped API responses."""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any, Dict, Optional


class ResponseCache:
    def __init__(self, ttl_seconds: float = 30.0, max_entries: int = 256) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    @staticmethod
    def key(namespace: str, workspace_id: str, payload: Dict[str, Any]) -> str:
        encoded = json.dumps({"workspace_id": workspace_id, "payload": payload}, sort_keys=True, default=str).encode()
        return f"{namespace}:{hashlib.sha256(encoded).hexdigest()}"

    def get(self, key: str) -> Optional[Any]:
        item = self._items.get(key)
        if item is None:
            return None
        expires_at, value = item
        if self.ttl_seconds and time.monotonic() >= expires_at:
            self._items.pop(key, None)
            return None
        self._items.move_to_end(key)
        return value

    def set(self, key: str, value: Any) -> None:
        expires_at = time.monotonic() + self.ttl_seconds if self.ttl_seconds else float("inf")
        self._items[key] = (expires_at, value)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()
