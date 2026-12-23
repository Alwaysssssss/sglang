# SPDX-License-Identifier: Apache-2.0
"""Small, worker-local LRU stores for clean, immutable conditioning data."""

from collections import OrderedDict


class ConditionCache:
    """The model and recipe are fixed for the lifetime of the owning worker."""

    def __init__(self, capacity, *, max_text_bytes=1 << 30):
        if not 1 <= capacity <= 32:
            raise ValueError("Expected 1 to 32 entries per conditioning cache")
        if max_text_bytes < 0:
            raise ValueError("Expected a nonnegative text cache budget")
        self.capacity = capacity
        self.max_text_bytes = max_text_bytes
        self._stores = {}

    def get(self, kind, key):
        store = self._stores.get(kind)
        if store is None or key not in store:
            return None
        store.move_to_end(key)
        return store[key]

    def put(self, kind, key, value):
        store = self._stores.setdefault(kind, OrderedDict())
        store[key] = value
        store.move_to_end(key)
        if len(store) > self.capacity:
            store.popitem(last=False)

    @property
    def text_bytes(self):
        return sum(
            tensor.nbytes
            for entry in self._stores.get("text", {}).values()
            for tensor, _ in entry.values()
        )

    def text_stats(self):
        return {
            "entries": len(self._stores.get("text", {})),
            "bytes": self.text_bytes,
            "max_bytes": self.max_text_bytes,
        }

    def remember_text(self, key, result):
        """Snapshot the complete text condition, including any refinement."""
        size = sum(t.nbytes for t in result.values())
        store = self._stores.setdefault("text", OrderedDict())
        store.pop(key, None)
        if size > self.max_text_bytes:
            return
        while (
            len(store) >= self.capacity or self.text_bytes + size > self.max_text_bytes
        ):
            store.popitem(last=False)
        store[key] = {
            name: (t.detach().to("cpu", copy=True), t.device)
            for name, t in result.items()
        }

    def clear(self):
        self._stores.clear()
