import logging
import sys

logger = logging.getLogger("fastpf")
logger.addHandler(logging.NullHandler())

_LOGLEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "OFF": logging.CRITICAL + 1,
}

_stream_handler = None


def seconds_to_string(time_s):
    """Format a duration in seconds as a short human-readable string."""
    if time_s >= 3600:
        hours, rest_s = divmod(round(time_s), 3600)
        minutes, seconds = divmod(rest_s, 60)
        return f"{hours}h {minutes}min {seconds}s"
    if time_s >= 60:
        minutes, seconds = divmod(round(time_s), 60)
        return f"{minutes}min {seconds}s"
    if time_s >= 1:
        return f"{time_s:.3f}s"
    return f"{time_s * 1000:.3f}ms"


def set_loglevel(loglevel):
    """Print fastpf log messages to stdout.

    fastpf is silent by default. `loglevel` is one of "DEBUG", "INFO",
    "WARNING", "ERROR" or "OFF" (case-insensitive). "INFO" prints one summary
    line per power flow call.
    """
    global _stream_handler

    level_name = str(loglevel).upper()
    if level_name not in _LOGLEVELS:
        raise ValueError(
            f"loglevel must be one of {', '.join(_LOGLEVELS)}, not {loglevel!r}"
        )

    if _stream_handler is not None:
        logger.removeHandler(_stream_handler)
        _stream_handler = None

    logger.setLevel(_LOGLEVELS[level_name])

    if level_name != "OFF":
        _stream_handler = logging.StreamHandler(sys.stdout)
        _stream_handler.setFormatter(
            logging.Formatter("%(asctime)s | fastpf | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(_stream_handler)
