"""日志。统一 tag ``Xz``，和 Android 版保持一致，方便照着 logcat 的习惯看。"""

from __future__ import annotations

import logging
import sys

_TAG = "Xz"
_configured = False


class _TagFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return f"{_TAG} {super().format(record)}"


def setup(level: str = "INFO") -> None:
    """配置根日志。重复调用只生效一次。"""
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_TagFormatter("%(asctime)s %(levelname)-5s %(message)s", "%H:%M:%S"))
    root = logging.getLogger("xz")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False
    _configured = True


def get(name: str) -> logging.Logger:
    if not _configured:
        setup()
    return logging.getLogger(f"xz.{name}")
