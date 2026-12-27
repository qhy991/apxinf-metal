"""Page-aligned request-local expert memory. No system-wide settings change."""

import ctypes as ct
import mmap
import os
import numpy as np
from scales import PAGE, MATRIX, WEIGHTS

system = ct.CDLL(None, use_errno=True)
for call in (system.mlock, system.munlock):
    call.argtypes = [ct.c_void_p, ct.c_size_t]
    call.restype = ct.c_int


class Pinned:
    def __init__(self, rows):
        if not 0 < rows <= 64:
            raise ValueError("Use 1 to 64 resident rows")
        n = WEIGHTS * rows
        self.area = mmap.mmap(
            -1,
            n,
            flags=mmap.MAP_ANON | mmap.MAP_PRIVATE,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self.data = np.frombuffer(self.area, dtype=np.uint8).reshape(rows, 3, MATRIX)
        if self.data.ctypes.data % PAGE or n % PAGE:
            raise ValueError("Bad memory alignment")
        if system.mlock(self.data.ctypes.data, n):
            code = ct.get_errno()
            self.data = None
            self.area.close()
            raise OSError(code, os.strerror(code))

    def release(self):
        if self.data is not None:
            if system.munlock(self.data.ctypes.data, self.data.nbytes):
                code = ct.get_errno()
                raise OSError(code, os.strerror(code))
            self.data = None
            self.area.close()
