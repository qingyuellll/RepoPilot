"""统一日志：取代散落在各处的 print。

原则：降级必告警、失败必带原因。trace 记录的是"过程"，这里记录的是"状态"，
两者互补，互不替代。
"""
from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"
_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        logging.basicConfig(level=logging.INFO, format=_FORMAT, stream=sys.stderr)
        _configured = True
    return logging.getLogger(name)
