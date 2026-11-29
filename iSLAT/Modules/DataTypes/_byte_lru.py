"""Thread-safe LRU cache bounded by a byte count (shared by the convolution and overlap caches)."""
import threading
from collections import OrderedDict


class ByteLRU:
    """Thread-safe LRU (key -> value) bounded by an explicit byte count."""

    def __init__(self, max_bytes):
        self.max_bytes = int(max_bytes)
        self._entries = OrderedDict()
        self._nbytes = 0
        self._lock = threading.Lock()

    def get(self, key, verify=None):
        """Return the value stored under *key* (if ``verify(value)`` is true when given)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or (verify is not None and not verify(entry[0])):
                return None
            self._entries.move_to_end(key)
            return entry[0]

    def put(self, key, value, nbytes):
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._nbytes -= old[1]
            if nbytes > self.max_bytes:
                return
            self._entries[key] = (value, nbytes)
            self._nbytes += nbytes
            while self._nbytes > self.max_bytes:
                _, (_, nb) = self._entries.popitem(last=False)
                self._nbytes -= nb

    def resize(self, max_bytes):
        with self._lock:
            self.max_bytes = int(max_bytes)
            while self._nbytes > self.max_bytes and self._entries:
                _, (_, nb) = self._entries.popitem(last=False)
                self._nbytes -= nb

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._nbytes = 0

    @property
    def nbytes(self):
        return self._nbytes

    def __len__(self):
        return len(self._entries)
