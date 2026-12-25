"""
DigitizeConfig - timing parameters and the rest-window budget of beck-view-digitize.

Plain Python module (no Cython): it is imported by DigitizeVideo.pyx AND by Ft232hConnector.pyx.
It must not import either of them (DigitizeVideo cimports Ft232hConnector, so the other
direction would be circular).

The model behind the numbers is described at the top of DigitizeVideo.pyx.
"""

import json
import logging
import math
from pathlib import Path

CONFIG_FILE_NAME = ".beck-view-digitize.json"
DEFAULT_PROJECTOR_FPS = 18
DEFAULT_EXPOSURE_S = 1.0 / 125.0
DEFAULT_DATA_TRANSPORT_S = 1.0 / 400.0
DEFAULT_SAFETY_MARGIN_S = 0.001
DEFAULT_READOUT_S = 0.0
DEFAULT_FOURCC = "MJPG"
# OK1 pulse of the projector (beck-view-connector: FRAME_ADVANCE_DURATION_US = 14000)
DEFAULT_OK_PULSE_WIDTH_S = 0.014
# the poller sleeps this long after a trigger before it starts to wait for OK1 to drop
DEFAULT_POLL_SKIP_S = 0.002
# reserve on top of the expected OK1 wait time before "High latency" is reported
DEFAULT_LATENCY_TOLERANCE_S = 0.003
# allowed values of "fourcc"; "" = CAP_PROP_FOURCC is not touched. A FOURCC code has exactly 4
# characters, so the H.264 code is "H264"; the spellings "H.264" and "H.124" are accepted as aliases.
FOURCC_ALLOWED = ("MJPG", "MPG4", "H264", "H265", "YUYV", "YUY2", "MP4V", "AVC1", "XVID", "H124", "MSWF", "")
_FOURCC_ALIASES = {"H.264": "H264", "H.124": "H264"}

# width of the shutter blade in degrees (the lens is covered by it during film transport)
DEFAULT_SHUTTER_DEGREES = 70.0


def _parse_seconds(value):
    """A number of seconds, or a fraction string such as "1/125"."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a number")
    if isinstance(value, (int, float)):
        v = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if "/" in text:
            num, den = text.split("/", 1)
            v = float(num) / float(den)
        else:
            v = float(text)
    else:
        raise ValueError(f"unsupported type {type(value).__name__}")
    if not math.isfinite(v):
        raise ValueError("not a finite number")
    return v


def _parse_fourcc(value) -> str:
    """Normalize the "fourcc" setting; raises ValueError for anything not in FOURCC_ALLOWED."""
    if not isinstance(value, str):
        raise ValueError(f"must be a string, one of {', '.join(repr(v) for v in FOURCC_ALLOWED)}")
    text = value.strip().upper()
    text = _FOURCC_ALIASES.get(text, text)
    if text not in FOURCC_ALLOWED:
        raise ValueError(f"allowed values: {', '.join(repr(v) for v in FOURCC_ALLOWED)}")
    return text


# json key -> (result key, default, lower limit (inclusive), upper limit (exclusive), what is wrong)
_CONFIG_KEYS = {
    "camera_exposure":               ("exposure", DEFAULT_EXPOSURE_S, 1e-6, 1.0, "must be in 1 us .. 1 s"),
    "data_transport_duration":       ("transport", DEFAULT_DATA_TRANSPORT_S, 0.0, 1.0, "must be in 0 .. 1 s"),
    "safety_margin":                 ("margin", DEFAULT_SAFETY_MARGIN_S, 0.0, 1.0, "must be in 0 .. 1 s"),
    "rotating_shutter_angle":        ("shutter_degrees", DEFAULT_SHUTTER_DEGREES, 0.0, 360.0, "must be in 0 .. <360 degrees"),
    "rotating_shutter_readout_time": ("readout", DEFAULT_READOUT_S, 0.0, 1.0, "must be in 0 .. 1 s"),
    # FT232H poller (Ft232hConnector): the "High latency" threshold is derived from these three values,
    #   latency_threshold = max(0, ok_pulse_width - poll_skip) + latency_tolerance
    "ok_pulse_width":                ("ok_pulse", DEFAULT_OK_PULSE_WIDTH_S, 0.001, 1.0, "must be in 1 ms .. 1 s"),
    "poll_skip":                     ("poll_skip", DEFAULT_POLL_SKIP_S, 0.0, 0.1, "must be in 0 .. 100 ms"),
    "latency_tolerance":             ("latency_tol", DEFAULT_LATENCY_TOLERANCE_S, 0.0, 1.0, "must be in 0 .. 1 s"),
}


def load_digitize_config(path=None, logger=None) -> dict:
    """
    Read the rarely changed timing parameters from ~/.beck-view-digitize.json.

    Missing file -> defaults. A missing key -> default for that key. An invalid value -> error
    message and default for that key. Unknown keys are reported (typos). Never raises.
    """
    log = logger or logging.getLogger(__name__)
    cfg_path = Path(path) if path is not None else Path.home() / CONFIG_FILE_NAME
    result = {name: default for name, default, _lo, _hi, _msg in _CONFIG_KEYS.values()}
    result["fourcc"] = DEFAULT_FOURCC
    result["path"] = None

    if not cfg_path.is_file():
        log.info(f"No {cfg_path} found - using the default timing parameters")
        return result

    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            raise ValueError("top level must be a JSON object")
    except Exception as e:
        log.error(f"Cannot read {cfg_path}: {e} - using the default timing parameters")
        return result

    result["path"] = str(cfg_path)
    for key, value in raw.items():
        if key == "fourcc":
            try:
                result["fourcc"] = _parse_fourcc(value)
                if isinstance(value, str) and value.strip().upper() in _FOURCC_ALIASES:
                    log.warning(f"{cfg_path}: fourcc {value!r} read as 'H264' (a FOURCC code has 4 characters)")
            except Exception as e:
                log.error(f"{cfg_path}: invalid fourcc={value!r} ({e}) - using default {DEFAULT_FOURCC!r}")
            continue
        spec = _CONFIG_KEYS.get(key)
        if spec is None:
            log.warning(f"{cfg_path}: unknown key '{key}' ignored (known: fourcc, {', '.join(_CONFIG_KEYS)})")
            continue
        name, default, lo, hi, msg = spec
        try:
            v = _parse_seconds(value)
            if not (lo <= v < hi):
                raise ValueError(msg)
            result[name] = v
        except Exception as e:
            log.error(f"{cfg_path}: invalid {key}={value!r} ({e}) - using default {default}")
    return result


def compute_budget(cycle: float, period: float, exposure: float, readout: float,
                   margin: float, shutter_degrees: float) -> dict:
    """
    Rest-window budget (see the model description at the top of this file).

    cycle   projector cycle T_p in s (nominal 1/projector_fps or measured)
    period  camera frame period in s (nominal 1/camera_fps or measured)
    Returns open/dark time, d_min = E + R, window L, guaranteed / possible frames and the
    highest projector speed that still guarantees one frame.
    """
    open_fraction = (360.0 - shutter_degrees) / 360.0
    t_open = open_fraction * cycle
    dmin = exposure + readout
    window = t_open - dmin - margin
    if window < 0.0:
        guaranteed = 0
        possible = 0
    else:
        guaranteed = int(math.floor(window / period + 1e-9))
        possible = guaranteed + 1
    return {
        "open_fraction": open_fraction,
        "cycle": cycle,
        "period": period,
        "t_open": t_open,
        "t_dark": cycle - t_open,
        "dmin": dmin,
        "window": window,
        "guaranteed": guaranteed,
        "possible": possible,
        "max_projector_fps": open_fraction / (dmin + margin + period),
    }
