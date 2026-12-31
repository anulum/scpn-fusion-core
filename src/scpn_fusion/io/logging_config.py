# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Structured Logging Configuration
"""Structured logging helpers for SCPN Fusion Core."""

from __future__ import annotations

import json
import logging
import math
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Dict


def named_non_finite(value: Any) -> Any:
    """Return a log value in which JSON's missing numbers stand by their names.

    A record has to reach the reader even when it reports a number that is not
    finite, and JSON has no token for one.

    Parameters
    ----------
    value
        Value of a log record; mappings, lists and tuples are searched.

    Returns
    -------
    Any
        The same value with ``"nan"``, ``"inf"`` or ``"-inf"`` in place of
        every such number.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return str(float(value))
    if isinstance(value, Mapping):
        return {key: named_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [named_non_finite(item) for item in value]
    return value


class FusionJSONFormatter(logging.Formatter):
    """JSON Formatter for SCPN Fusion Core.

    Encodes log records as structured machine-readable JSON.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a ``LogRecord`` into a deterministic JSON payload.

        The payload includes UTC timestamp, logger level, module provenance, source
        position, rendered message, optional physics context, and optional
        exception tracebacks.  This guarantees that log emitters on control-path
        automation can be streamed into machine parsers without schema guessing.

        Returns
        -------
        str
            Compact JSON document for the incoming record.
        """
        log_data: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.module,
            "filename": record.filename,
            "line": record.lineno,
            "message": record.getMessage(),
        }

        # Include extra attributes if provided via 'extra' kwarg
        if hasattr(record, "physics_context"):
            log_data["physics_context"] = record.physics_context

        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(named_non_finite(log_data), allow_nan=False)


def setup_fusion_logging(
    level: int = logging.INFO, json_output: bool = True, log_file: str | None = None
) -> None:
    """
    Initialize structured logging for ``scpn_fusion``.

    Parameters
    ----------
    level:
        Log level passed to the package root logger.
    json_output:
        When true, emit JSON records; when false, emit formatted text.
    log_file:
        Optional path for a second output sink.
    """
    root_logger = logging.getLogger("scpn_fusion")
    root_logger.setLevel(level)

    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    if json_output:
        console_handler.setFormatter(FusionJSONFormatter())
    else:
        console_handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s in %(module)s: %(message)s")
        )
    root_logger.addHandler(console_handler)

    # Optional File Handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            FusionJSONFormatter()
            if json_output
            else logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        root_logger.addHandler(file_handler)

    root_logger.info("Structured logging initialized", extra={"json_enabled": json_output})
