"""`xmonitor-guard` — Zero-dependency Progressive SSE guard gateway & agent enforcement engine."""

from .proxy import AxisRule, GuardPolicy, VerdictStore, create_guard_proxy_server, main, probe_to_axis

__version__ = "0.2.1"

__all__ = [
    "AxisRule",
    "GuardPolicy",
    "VerdictStore",
    "create_guard_proxy_server",
    "main",
    "probe_to_axis",
    "__version__",
]
