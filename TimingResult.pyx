# TimingResult.pyx
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True

import numpy as np
from cython cimport boundscheck, wraparound

@boundscheck(False)
@wraparound(False)
cdef class TimingResult:
    def __init__(self, int max_frames):
        self.max_frames = max_frames
        self.size = 0

        # allocate NumPy array backing storage
        arr = np.zeros((max_frames, 7), dtype=np.float64)

        # create memoryview
        self.buf = arr                        # time spent for the complete previous cycle

    cdef void append(self, double count, double cycle, double work,
                     double latency, double wait_time, double total_work) except *:
        cdef int i = self.size
        if i >= self.max_frames:
            self._overflow = True      # stop silently dropping
            return
        cdef double[:, :] v = self.buf
        v[i, 0] = count;
        v[i, 1] = cycle;
        v[i, 2] = work
        v[i, 4] = latency;
        v[i, 5] = wait_time;
        v[i, 6] = total_work
        self.size = i + 1

    #
    # Provide a Python-accessible property for DigitizeVideo
    #
    def to_numpy(self):
        """Return only the valid rows as NumPy array (copy!)."""
        import numpy as np
        return np.asarray(self.buf[:self.size, :])
