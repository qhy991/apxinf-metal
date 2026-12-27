"""Bounded, request-local storage for lossless DeepSeek routed rows."""

import fcntl
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

ROW_BYTES = 18800640
RESERVE = 15 << 30


class Bank:
    def __init__(self, root, layout, capacity, opener, record, pool):
        self.file_root = root
        self.layout = layout
        self.record = record
        self.opener = opener
        self.pool = pool
        self.capacity = min(
            capacity, max(0, (shutil.disk_usage(root).free - RESERVE) // ROW_BYTES)
        )
        self.file = tempfile.TemporaryFile(dir=root)
        self.fd = self.file.fileno()
        fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)
        fcntl.fcntl(self.fd, fcntl.F_RDAHEAD, 0)
        self.slots = {}
        self.heat = Counter()
        self.writer = ThreadPoolExecutor(1)
        self.reader = ThreadPoolExecutor(3)
        self.last = None
        self.writes = 0

    def close(self):
        try:
            self.flush()
        finally:
            self.writer.shutdown()
            self.reader.shutdown()
            self.file.close()

    def flush(self):
        if self.last:
            future = self.last
            self.last = None
            for key, slot in future.result():
                self.slots[key] = slot

    def _save(self, items):
        done = []
        for key, slot, views in items:
            if os.pwritev(self.fd, views, slot * ROW_BYTES) != ROW_BYTES:
                raise IOError("short expert cache write")
            done.append((key, slot))
        return done
