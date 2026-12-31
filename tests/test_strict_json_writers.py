# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — strict JSON writer tests
"""Tests that no JSON of the package holds NaN or an infinity.

Python writes both by default, and no other reader has to accept them.
"""

from __future__ import annotations

import ast
import json
import logging
import math
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest

from scpn_fusion.core.checkpoint import load_checkpoint, save_checkpoint
from scpn_fusion.io.logging_config import FusionJSONFormatter

SOURCE = Path(__file__).resolve().parents[1] / "src" / "scpn_fusion"
#: Writers that are not strict yet. Preprint 003 is bound to the bytes of the
#: controller, so its step log follows with the next revision of the paper. The
#: federation document holds text and whole numbers only; it follows when the
#: tests with the optional studio package measure their coverage.
NOT_STRICT_YET = {"controller.py": 2, "federation.py": 1}


def _refuse(token: str) -> NoReturn:
    """Stop at a number that JSON does not know."""
    raise AssertionError(f"not a JSON number: {token}")


def _writer_calls(tree: ast.AST) -> list[ast.Call]:
    """Return the calls of ``json.dump`` and ``json.dumps``."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"dump", "dumps"}
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "json"
    ]


def test_every_writer_of_the_package_refuses_a_number_that_json_does_not_know() -> None:
    """Each call states ``allow_nan=False``, and no module renames the writers."""
    found = 0
    waiting: dict[str, int] = {}
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            assert not (isinstance(node, ast.ImportFrom) and node.module == "json"), path
            if isinstance(node, ast.Import):
                assert not [one for one in node.names if one.name == "json" and one.asname], path
        for call in _writer_calls(tree):
            found += 1
            stated = {word.arg: ast.unparse(word.value) for word in call.keywords}
            if stated.get("allow_nan") != "False":
                waiting[path.name] = waiting.get(path.name, 0) + 1
    assert found >= 40
    assert waiting == NOT_STRICT_YET


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_refused_checkpoint_leaves_the_former_one(tmp_path: Path, value: float) -> None:
    """The text is formed before the file is opened, so nothing is cut off."""
    path = tmp_path / "state.json"
    save_checkpoint(path, {"psi": np.array([1.0, 2.0])}, 3, {"loss": 0.5})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="not JSON compliant"):
        save_checkpoint(path, {"psi": np.array([1.0, value])}, 4, {"loss": 0.5})
    assert path.read_bytes() == before
    assert load_checkpoint(path)[1] == 3


def test_a_log_record_names_the_numbers_that_json_does_not_know() -> None:
    """The record reaches the reader, as JSON, with the names of the numbers."""
    record = logging.LogRecord("run", logging.WARNING, __file__, 1, "diverged", None, None)
    record.physics_context = {"q": math.nan, "limits": (math.inf, -math.inf, 1.5), "step": 7}
    text = FusionJSONFormatter().format(record)
    context = json.loads(text, parse_constant=_refuse)["physics_context"]
    assert context == {"q": "nan", "limits": ["inf", "-inf", 1.5], "step": 7}
