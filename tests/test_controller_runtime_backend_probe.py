# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""The probe of the optional Rust runtime, with the real extension and without it."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import coverage
import numpy as np
import pytest

from scpn_fusion.core._multi_compat import dispatch_rust_symbol
from scpn_fusion.scpn.controller_runtime_backend import (
    FloatArray,
    probe_rust_runtime_bindings,
)

ROOT = Path(__file__).resolve().parents[1]
PROBE_WITHOUT_EXTENSION = """
import importlib.util, json
import coverage
coverage.process_startup()
from scpn_fusion.scpn.controller_runtime_backend import probe_rust_runtime_bindings
print(json.dumps({
    "extension": importlib.util.find_spec("scpn_fusion_rs") is not None,
    "probe": probe_rust_runtime_bindings(),
}))
"""


def vector(*values: float) -> FloatArray:
    """Return the values as the array type that the runtime takes."""
    return np.array(values, dtype=np.float64)


def test_probe_returns_the_functions_of_the_installed_extension() -> None:
    """With the extension the probe hands out its three functions and no others."""
    extension = importlib.import_module("scpn_fusion_rs")

    assert probe_rust_runtime_bindings() == (
        True,
        extension.scpn_dense_activations,
        extension.scpn_marking_update,
        extension.scpn_sample_firing,
    )


def test_the_functions_of_the_probe_compute_one_step_of_a_net() -> None:
    """The three functions take the arguments of the controller and give the known result."""
    has_runtime, dense_fn, update_fn, sample_fn = probe_rust_runtime_bindings()

    assert has_runtime is True
    assert dense_fn is not None and update_fn is not None and sample_fn is not None
    # Two transitions read two places: 1 * 0.5 + 2 * 0.25 and 3 * 0.25.
    weights = np.array([[1.0, 2.0], [0.0, 3.0]], dtype=np.float64)
    np.testing.assert_array_equal(dense_fn(weights, vector(0.5, 0.25)), [1.0, 0.75])
    # The first place loses its token, the second one gains half a token.
    moved = update_fn(vector(0.5, 0.25), vector(0.5, 0.0), vector(0.0, 1.0), vector(1.0, 0.5))
    np.testing.assert_array_equal(moved, [0.0, 0.75])
    # A transition that cannot fire and one that always fires need no luck.
    np.testing.assert_array_equal(sample_fn(vector(0.0, 1.0), 8, 7, False), [0.0, 1.0])


def test_probe_reports_no_runtime_without_the_extension(tmp_path: Path) -> None:
    """An interpreter whose packages lack the extension gets no function at all."""
    packages = tmp_path / "packages-without-the-extension"
    packages.mkdir()
    assert np.__file__ is not None
    for entry in Path(np.__file__).resolve().parents[1].iterdir():
        if not entry.name.startswith("scpn_fusion") and entry.suffix != ".pth":
            (packages / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(packages))),
    }
    measurement = coverage.Coverage.current()
    if measurement is not None and measurement.config.config_file is not None:
        environment["COVERAGE_PROCESS_START"] = measurement.config.config_file

    # -S leaves out the installed packages, so that only the ones above are found.
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", PROBE_WITHOUT_EXTENSION],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "extension": False,
        "probe": [False, None, None, None],
    }


@pytest.mark.parametrize(
    ("name", "error"), [("no_such_function", AttributeError), ("__name__", TypeError)]
)
def test_the_dispatcher_refuses_what_the_extension_does_not_offer(
    name: str, error: type[Exception]
) -> None:
    """A missing name and a name that is no function raise errors that the probe reads as absence."""
    with pytest.raises(error, match=name):
        dispatch_rust_symbol(name)


def test_float_array_alias_accepts_numpy_float_vectors() -> None:
    """Keep the exported runtime array alias importable for typed call sites."""
    values: FloatArray = np.array([1.0, 2.0], dtype=np.float64)

    assert values.dtype == np.float64
    assert values.shape == (2,)
