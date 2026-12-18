# Ft232hConnector.pyx
# cython: boundscheck=False, wraparound=False, cdivision=True
# distutils: language = c

"""
FT232H connector for beck-view-digitize.

- Polls the GPIO pins on a dedicated thread and publishes events via a reactivex Subject.
- The poller can be stopped (stop()/close()) and always ends with exactly one of
  on_completed() (EOF, maximum count, USB error) or a silent exit when it was stopped
  from outside (the party that requests the stop owns the shutdown).
- Thread-safe timing collection in the TimingResult singleton.

Changes against the previous version
- stop() really stops the poller (stop event is set and checked) and never tries to join
  the calling thread.
- Errors inside the poller (e.g. USB errors) are logged and still end in on_completed(),
  so the frames captured so far are written to disk instead of being lost.
- End of film: the first read with D7 high ends the film. There is NO debounce, a glitch on
  D7 ends the film (a check over several consecutive reads is not implemented).
- Waiting for OK1 to drop ends as soon as stop() is requested; there is no other timeout.
- One log handler only (no duplicated lines with --gui).
- The unused SIGINT handler/global 'sigsub' is gone; DigitizeVideo owns signal handling.
- The "High latency" threshold is derived from ~/.beck-view-digitize.json (see DigitizeConfig.py):
      latency_threshold = ok_pulse_width + latency_tolerance
  ok_pulse_width must match FRAME_ADVANCE_DURATION_US of beck-view-connector.
"""

import cython
from cython.view cimport array

import os
import logging
import sys
import time
import threading

import usb

from pyftdi.gpio import GpioAsyncController

from reactivex import Subject

from TimingResult cimport TimingResult as CTimingResult
from TimingResult import TimingResult as PyTimingResult

from DigitizeConfig import (
    DEFAULT_LATENCY_TOLERANCE_S,
    DEFAULT_OK_PULSE_WIDTH_S,
    DEFAULT_POLL_SKIP_S,
    load_digitize_config,
)

cdef object timing = None  # python singleton (holds PyTimingResult instance)
# C-level module global (must match .pxd)
cdef CTimingResult timing_view  # initially NULL

_LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# raster correction: creep towards the detections per period (see _RasterClock)
RASTER_LEAK_S = 0.0003


def _env_flag(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "off", "no", "")


_RASTER_CORRECTION = _env_flag("BECK_RASTER_CORRECTION", True)

# per trigger (index = frame count): gap_ms and correction_ms, filled by the poller
_diag_gap = []
_diag_corr = []


def set_raster_correction(enabled):
    """Switch the time stamp correction on or off. Takes effect when the poller starts."""
    global _RASTER_CORRECTION
    _RASTER_CORRECTION = bool(enabled)


def get_trigger_diag(int count):
    """(gap_ms, correction_ms) of trigger `count`, (nan, nan) if unknown."""
    if 0 <= count < len(_diag_gap):
        return _diag_gap[count], _diag_corr[count]
    return float("nan"), float("nan")


# ---- _RasterClock (tested separately, keep self-contained) ----
class _RasterClock:
    """
    Estimates the true time of the projector's OK1 edge from the (late) detection time stamps.

    The projector runs evenly, the poller can only detect an edge too late (never too early):
        detected_k = true_k + delta_k,  delta_k >= 0  (read cycle, scheduler, GIL, USB)
    So the true edges lie on a regular raster and every detection lies on or after it. The raster
    is followed from below ("lower envelope"):
        estimate_k = min(detected_k, estimate_k-1 + n * (period + leak))
    n = number of projector periods since the last detection (2 after one missed trigger).
    The period is the average over the last `history` detections (long baseline, so single late
    detections hardly matter). `leak` lets the estimate creep towards the detections, so it can
    never run away to the early side if the period estimate is slightly too short.
    The correction (detected - estimate) is limited to `max_corr` (the OK pulse width: a later
    detection would have been a missed pulse). Without enough history, or if an interval does not
    fit the period (speed change, hiccup), the raw time stamp is used and the raster restarts.
    """

    def __init__(self, max_corr, leak, history=24, warmup=8, recent=4, recent_limit=0.005):
        self.max_corr = max_corr          # largest correction (= OK pulse width)
        self.leak = leak                  # creep towards the detections per period
        self.history = history            # detections used for the period
        self.warmup = warmup              # detections needed before correcting
        self.recent = recent              # sanity check: the last `recent` corrections ...
        self.recent_limit = recent_limit  # ... must not all be larger than this
        self.resets = 0
        self.reset()

    def reset(self):
        self._hist = []          # (frame index incl. missed ones, detection time)
        self._k = 0
        self._last_ts = None
        self._est = None
        self._corr = []
        self.period = None

    def _period(self):
        h = self._hist
        if len(h) < self.warmup:
            return None
        # no negative indices: the module is compiled with wraparound=False
        last = h[len(h) - 1]
        first = h[0]
        dk = last[0] - first[0]
        if dk <= 0:
            return None
        return (last[1] - first[1]) / dk

    def _restart(self, ts):
        self.resets += 1
        self.reset()
        self._last_ts = ts
        self._est = ts
        self._hist.append((0, ts))
        return ts

    def update(self, ts):
        """Returns the estimated true time of the edge detected at time stamp ts."""
        if self._last_ts is None:
            # first trigger: the interval before it is the wait for the projector, no information
            self._last_ts = ts
            self._est = ts
            self._hist.append((0, ts))
            return ts
        period = self._period()
        if period is None:
            n = 1
            est = ts
        else:
            # periods since the last estimate; the detection is late by at most max_corr, the
            # estimate is at most a few ms off, so n is unambiguous while max_corr < 0.9 * period
            x = (ts - self._est) / period
            n = max(1, int(x + 0.1))
            r = ts - (self._est + n * period)    # how far behind the raster the detection is
            if r > self.max_corr + 0.001 or r < -0.25 * period:
                return self._restart(ts)         # speed change or hiccup: raster is not valid
            est = min(ts, self._est + n * (period + self.leak))
            est = max(est, ts - self.max_corr)
        self._k += n
        self._hist.append((self._k, ts))
        if len(self._hist) > self.history:
            del self._hist[0]
        self._corr.append(ts - est)
        if len(self._corr) > self.recent:
            del self._corr[0]
            if min(self._corr) > self.recent_limit:
                # every recent detection "late": the raster is too early (projector slowed down)
                return self._restart(ts)
        self._last_ts = ts
        self._est = est
        self.period = period
        return est
# ---- end of _RasterClock ----


def _quantile(sorted_values, q):
    if not sorted_values:
        return float("nan")
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def _log_trigger_summary(logger, clock, ok_pulse):
    n = len(_diag_gap)
    if n == 0:
        return
    gaps = sorted(_diag_gap)
    corrs = sorted(_diag_corr)
    logger.info(
        f"[Ft232hConnector] trigger detection gap_ms: mean {sum(gaps) / n:.2f}, p95 {_quantile(gaps, 0.95):.2f}, "
        f"max {gaps[n - 1]:.2f} ({n} triggers; OK pulse {ok_pulse * 1000:.0f} ms)"
    )
    if clock is not None:
        logger.info(
            f"[Ft232hConnector] raster correction on: mean {sum(corrs) / n:.2f} ms, p95 {_quantile(corrs, 0.95):.2f} ms, "
            f"max {corrs[n - 1]:.2f} ms, {sum(1 for c in corrs if c > 5.0)} triggers corrected by more than 5 ms, "
            f"{clock.resets} raster restarts, projector period {(clock.period or 0.0) * 1000:.2f} ms"
        )
    else:
        logger.info("[Ft232hConnector] raster correction off: trigger time stamps are the detection times")


cdef class Ft232hConnector:
    """
    Ft232hConnector class for interfacing with the opto-coupler signals and controlling frame processing.

    This class provides the necessary functionality to control the digital signals from opto-couplers,
    manage frame processing, and handle the End Of Film (EoF) signal.

    Args:
        signal_subject: Subject -- A subject that emits signals triggered by opto-coupler OK1.

        max_count: int -- Emergency break if EoF (End of Film) is not recognized by opto-coupler OK2
    """

    # 15-m-Cassette about 3.600 frames (±50 frames due to exposure and cut tolerance at start and end)
    # 30-m-Cassette about 7.200 frames (±50 frames due to exposure and cut tolerance at start and end)
    # 60-m-Cassette about 14.400 frames (±50 frames due to exposure and cut tolerance at start and end)
    # 90-m-Cassette about 21.800 frames (±50 frames due to exposure and cut tolerance at start and end)
    # 180-m-Cassette about 43.600 frames (±50 frames due to exposure and cut tolerance at start and end)
    # 250-m-Cassette about 60.000 frames (±50 frames due to exposure and cut tolerance at start and end)


    def __init__(self, object signal_subject, int max_count, bint gui, object config=None):
        """
        - signal_subject: reactivex Subject for on_next/on_completed
        - max_count: maximum expected frames
        - gui: log to stdout
        - config: dict as returned by DigitizeConfig.load_digitize_config(); if None, the
          file ~/.beck-view-digitize.json is read here (keys ok_pulse, poll_skip, latency_tol)
        """
        self.INITIAL_COUNT = -1
        self.gui = gui

        self._initialize_logging()

        # latency threshold from the configuration:
        #   expected wait for OK1 to drop = ok_pulse_width - poll_skip
        #   threshold                      = expected wait + latency_tolerance
        if config is None:
            config = load_digitize_config(logger=self.logger)
        ok_pulse = float(config.get("ok_pulse", DEFAULT_OK_PULSE_WIDTH_S))
        self.ok_pulse = ok_pulse
        self.SKIP_S = float(config.get("poll_skip", DEFAULT_POLL_SKIP_S))
        latency_tol = float(config.get("latency_tol", DEFAULT_LATENCY_TOLERANCE_S))

        # time to wait for OK1 to drop after the trigger is about ok_pulse - work_time; more means a stall
        self.LATENCY_THRESHOLD = ok_pulse + latency_tol

        if self.SKIP_S >= ok_pulse:
            self.logger.warning(
                f"[Ft232hConnector] poll_skip {self.SKIP_S * 1000:.1f} ms is not shorter than ok_pulse_width "
                f"{ok_pulse * 1000:.1f} ms: OK1 will already be low when the poller starts waiting for it"
            )
        self.logger.info(
            f"[Ft232hConnector] OK1 pulse {ok_pulse * 1000:.1f} ms, poll skip {self.SKIP_S * 1000:.1f} ms, "
            f"tolerance {latency_tol * 1000:.1f} ms -> high-latency threshold {self.LATENCY_THRESHOLD * 1000:.1f} ms"
        )

        self.signal_subject = signal_subject
        self.max_count = max_count + 100
        self._timing_lock = threading.Lock()

        self._OK1_mask = 1 << 6         # ADBUS 6 (D6)
        self._END_OF_FILM_mask = 1 << 7 # ADBUS 7 (D7)

        # open FTDI device
        self._gpio = GpioAsyncController()

        # configure GPIO
        try:
            self._gpio.configure(
                'ftdi:///1',
                direction=0x0,
                #frequency=1000000, # 1 MHz
                initial=self._OK1_mask | self._END_OF_FILM_mask
            )
            self._gpio.set_direction(pins=self._END_OF_FILM_mask | self._OK1_mask,
                                     direction=self._END_OF_FILM_mask | self._OK1_mask)
            self._gpio.write(0x0)
            self._gpio.set_direction(pins=self._END_OF_FILM_mask | self._OK1_mask, direction=0x0)
        except Exception as e:
            self.logger.error(f"[Ft232hConnector] gpio configure/setup failed: {e}")
            # do not leave the USB device claimed
            try:
                self._gpio.close()
            except Exception:
                pass
            raise

        global timing, timing_view

        # timing singleton
        if timing is None:
            timing = PyTimingResult(self.max_count + 10)

        # store python-level and c-level handles
        self.timing_view = <CTimingResult> timing
        timing_view = self.timing_view   # assigns the C-level global

        # thread control
        self._stop_event = threading.Event()
        self._thread = None
        self.running = False

    def _initialize_logging(self) -> None:
        """
        Configure the logger of this module: exactly one handler, no propagation to the root
        logger (otherwise every line would show up twice when started from the GUI).
        """
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout if self.gui else sys.stderr)
            handler.setFormatter(logging.Formatter(_LOG_FORMAT))
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
            self.logger.propagate = False

    def _initialize_device(self) -> None:
        """
        Initialize the USB device based on Vendor and Product IDs.

        Raises:
            ValueError: If the USB device is not found.
        """
        # Find the USB device with specified Vendor and Product IDs
        self.dev = usb.core.find(idVendor=0x0403, idProduct=0x6014)
        if self.dev is None:
            self.logger.error(f"No USB device with 'vendor Id = 0x0403 and product id = 0x6014' found!")
            sys.exit(3)
        self.logger.info(f"USB device found: {self.dev}")

    def start(self) -> None:
        """Start the polling thread."""
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="ft232h-poller", daemon=True)
        self.running = True
        self._thread.start()
        self.logger.info("[Ft232hConnector] Ready to receive signals from projector")

    def stop(self, object timeout=2.0) -> None:
        """
        Stop the polling thread: set the stop event (checked by _poll_loop) and wait up to
        `timeout` seconds for the thread to end. Never joins the calling thread itself (stop()
        can be called from the poller thread's own callbacks). A poller that is stopped this way
        exits silently, without on_completed(): the caller owns the shutdown.
        """
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
            if thread.is_alive():
                self.logger.warning(f"[Ft232hConnector] poller thread still running after {timeout} s")
        self.running = False
        self.logger.info("[Ft232hConnector] Stopped receiving signals from projector")

    def close(self) -> None:
        """Stop poller and release GPIO/FTDI safely."""
        try:
            self.stop()
        except Exception as e:
            self.logger.debug(f"[Ft232hConnector] stop() raised during close: {e}")
        try:
            self._gpio.close()
        except Exception as e:
            self.logger.debug(f"[Ft232hConnector] gpio.close() raised: {e}")

    def signal_input(self):
        self.start()

    def _poll_loop(self) -> None:
        """Poll GPIO and publish events to the Subject."""
        cdef int pins, last_pins, count
        _ok = self._OK1_mask
        _eof = self._END_OF_FILM_mask

        ok_pulse = self.ok_pulse

        subj = self.signal_subject
        stop_event = self._stop_event
        LATENCY_THRESHOLD = self.LATENCY_THRESHOLD
        timing_view = self.timing_view
        buf = self.timing_view.buf

        count = self.INITIAL_COUNT
        start_cycle = time.perf_counter()
        wait_time = start_cycle
        wait_time_start = start_cycle

        # The OK1 pulse is ok_pulse_width long (FRAME_ADVANCE_DURATION_US of beck-view-connector).
        # Sleeping poll_skip first wakes up early enough and releases the GIL instead of polling.
        SKIP_S = self.SKIP_S

        raster_on = _RASTER_CORRECTION
        clock = _RasterClock(ok_pulse, RASTER_LEAK_S) if raster_on else None
        del _diag_gap[:]
        del _diag_corr[:]
        if raster_on:
            self.logger.info(f"[Ft232hConnector] raster correction of trigger time stamps is ON (BECK_RASTER_CORRECTION=0 switches it off)")
        else:
            self.logger.info("[Ft232hConnector] raster correction of trigger time stamps is OFF")

        pins = self._gpio.read(1, True)
        t_low = time.perf_counter()   # time of the last read that showed OK1 low

        # No debounce on D7: the first read with D7 high ends the film.
        while (pins & _eof) != _eof and count < self.max_count and not stop_event.is_set():
            # rising edge detection for OK1
            if (pins & _ok) == _ok:
                stop_cycle = time.perf_counter()
                gap = stop_cycle - t_low            # the edge happened somewhere in this interval
                total = stop_cycle - start_cycle
                start_cycle = stop_cycle
                wait_time = stop_cycle - wait_time_start

                count += 1

                # time stamp of the trigger: detection time, or the estimated true time of the edge
                trigger_ts = clock.update(stop_cycle) if clock is not None else stop_cycle
                _diag_gap.append(gap * 1000.0)
                _diag_corr.append((stop_cycle - trigger_ts) * 1000.0)
                if gap > ok_pulse:
                    self.logger.warning(f"[Ft232hConnector] Trigger {count} detected late: gap {gap * 1000:.1f} ms > OK pulse {ok_pulse * 1000:.0f} ms")

                # trigger frame capture
                subj.on_next((count, trigger_ts))

                # register working time spent in DigitizeVideo
                work_time = time.perf_counter() - start_cycle

                # duration of OK signal if fixed - instead of polling first sleep a while which also releases the GIL
                time.sleep(max(0.0, ok_pulse - work_time))

                # busy-wait for OK1 to drop
                pins = self._gpio.read(1, True)
                while ((pins & _ok) == _ok):
                    pins = self._gpio.read(1, True)
                t_low = time.perf_counter()   # last read showed OK1 low
                latency = t_low - start_cycle

                with self._timing_lock:
                    try:
                        timing_view.append(
                            count,
                            float(time.perf_counter() - start_cycle), # frame capture + latency
                            float(work_time),                         # frame capture from polling loop
                            0.0,                                      # capture duration
                            float(latency),                           # latency - additional wait time until _ok signal is low again
                            float(wait_time),                         # wait time
                            float(total)                              # time spent for the complete previous cycle
                        )
                    except Exception:
                        self.logger.warning(f"[Ft232hConnector] Could not add data to timing_view {count=}")
                        pass

                if latency > LATENCY_THRESHOLD:
                    self.logger.warning(f"[Ft232hConnector] High latency {latency:.6f}s for frame {count}")

                if count > 3:
                    # floating average speed based on total cycle time
                    avg = (buf[count - 3, 6] + buf[count - 2, 6] + buf[count - 1, 6]) / 3.0
                    if total > (1.5 * avg):
                        self.logger.warning(f"[Ft232hConnector] Missed trigger ? {total=:.3f}s > {(1.5 * avg):.3f}s) at frame {count}")
                    elif total < (0.75 * avg):
                        self.logger.warning(f"[Ft232hConnector] Unexpected short cycle: {total=:.3f}s < {(0.75 * avg):.3f}s) at frame {count}")

                wait_time_start = time.perf_counter()

            pins = self._gpio.read(1, True)
            if (pins & _ok) != _ok:
                t_low = time.perf_counter()

        # stopped from outside: exit silently, the party that requested the stop owns the shutdown
        if stop_event.is_set():
            self.logger.info("[Ft232hConnector] Poller stopped on request")
            return

        # --- END OF FILM ---
        if (pins & _eof) == _eof:
            self.logger.info("[Ft232hConnector] EOF encountered!")
        else:
            self.logger.info(f"[Ft232hConnector] count of frames reached or superseeded maximum count = {self.max_count}!")

        _log_trigger_summary(self.logger, clock, ok_pulse)

        # Signal the completion of frame processing and EoF detection
        try:
            subj.on_completed()
        except Exception as e:
            self.logger.error(f"[Ft232hConnector] on_completed failed: {e}")


    def log_timing_results(self):
        """
        Log all collected timing_view entries.
        Safe for Cython memoryview layout used in TimingResult.
        """
        cdef double[:, :] buf

        with self._timing_lock:
            tv = self.timing_view
            total = tv.size

            self.logger.info(f"[Ft232hConnector] Logging timing_view with {total} entries")

            buf = tv.buf

            for i in range(total):
                try:
                    self.logger.info(
                        f"timing[{i}]: "
                        f"count={buf[i,0]:.0f}, "
                        f"cycle={buf[i,1]:.6f}, "
                        f"work={buf[i,2]:.6f}, "
                        f"read={buf[i,3]:.6f}, "
                        f"latency={buf[i,4]:.6f}, "
                        f"wait_time={buf[i,5]:.6f}, "
                        f"total_work={buf[i,6]:.6f}"
                    )
                except Exception as e:
                    self.logger.warning(f"[Ft232hConnector] Failed to read timing_view[{i}]: {e}")


cpdef CTimingResult get_timing_view():
    """
    Return the C-level TimingResult pointer (may be NULL if not initialized).
    Caller must not dereference without checking.
    """
    return timing_view

cpdef object get_timing():
    """Return the Python-level TimingResult singleton (or None)."""
    return timing




