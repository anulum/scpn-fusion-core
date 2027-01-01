#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
"""Tests for radial/toroidal nonlinear GK decomposition contracts."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_fusion.core.gk_domain_decomposition import (
    build_radial_toroidal_decomposition,
    decomposition_invariant_metrics,
    local_decomposed_phase_execution,
    local_multiprocess_rank_tile_execution,
    rank_tile_communication_contract,
    reconstruct_owned_phase_state,
    serial_halo_exchange,
)
from validation.benchmark_production_decomposition_contract import (
    DISTRIBUTED_RUNS_ENV,
    load_wheel_library,
    run_benchmark,
    write_reports,
)
import validation.benchmark_production_decomposition_contract as decomposition_contract

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the decomposition-contract reports to tmp_path, never the tracked copies.

    Existing tracked files are copied first so read-back and fallback paths
    see the same inputs as before.
    """
    for name in ("JSON_REPORT", "MD_REPORT"):
        default = getattr(decomposition_contract, name)
        target = tmp_path / default.name
        if default.exists():
            shutil.copy2(default, target)
        monkeypatch.setattr(decomposition_contract, name, target)
    return tmp_path


def test_default_output_paths_are_the_tracked_files() -> None:
    """The redirect is test-only; production writes the tracked directory."""
    assert decomposition_contract.REPORT_DIR == ROOT / "validation" / "reports"


def test_radial_toroidal_decomposition_covers_domain_once() -> None:
    plan = build_radial_toroidal_decomposition(
        n_radial=17,
        n_toroidal=9,
        n_theta=8,
        n_vpar=6,
        n_mu=4,
        radial_parts=4,
        toroidal_parts=3,
        halo=1,
    )

    assert plan.total_ranks == 12
    assert plan.total_owned_phase_cells == 17 * 9 * 8 * 6 * 4
    assert plan.owned_cell_imbalance <= 1.6
    assert plan.halo_overhead_ratio > 1.0
    plan.validate()


def test_decomposition_rejects_invalid_partition() -> None:
    with pytest.raises(ValueError, match="parts must not exceed axis size"):
        build_radial_toroidal_decomposition(
            n_radial=4,
            n_toroidal=4,
            n_theta=8,
            n_vpar=6,
            n_mu=4,
            radial_parts=5,
            toroidal_parts=1,
        )


def test_serial_halo_exchange_reconstructs_owned_5d_state_and_invariants() -> None:
    plan = build_radial_toroidal_decomposition(
        n_radial=17,
        n_toroidal=9,
        n_theta=4,
        n_vpar=3,
        n_mu=2,
        radial_parts=4,
        toroidal_parts=3,
        halo=1,
    )
    state: NDArray[np.float64] = np.arange(plan.total_owned_phase_cells, dtype=np.float64).reshape(
        plan.n_radial,
        plan.n_toroidal,
        plan.n_theta,
        plan.n_vpar,
        plan.n_mu,
    )

    local_tiles = serial_halo_exchange(plan, state)
    reconstructed = reconstruct_owned_phase_state(plan, local_tiles)
    metrics = decomposition_invariant_metrics(plan, state)

    assert len(local_tiles) == plan.total_ranks
    for local in local_tiles:
        tile = plan.tiles[local.rank]
        assert local.owned.shape[:2] == (tile.radial.size, tile.toroidal.size)
        assert local.with_halo.shape[:2] == (
            tile.radial_with_halo.size,
            tile.toroidal_with_halo.size,
        )
        np.testing.assert_allclose(
            local.with_halo,
            state[
                tile.radial_with_halo.start : tile.radial_with_halo.stop,
                tile.toroidal_with_halo.start : tile.toroidal_with_halo.stop,
            ],
        )
    np.testing.assert_allclose(reconstructed, state)
    assert metrics.halo_exchange_pass
    assert metrics.reconstruction_linf_error == 0.0
    assert metrics.inventory_relative_error == 0.0
    assert metrics.free_energy_relative_error == 0.0
    assert metrics.parallel_moment_relative_error == 0.0


def test_rank_tile_communication_contract_declares_neighbour_faces() -> None:
    plan = build_radial_toroidal_decomposition(
        n_radial=8,
        n_toroidal=6,
        n_theta=4,
        n_vpar=3,
        n_mu=2,
        radial_parts=2,
        toroidal_parts=3,
        halo=1,
    )

    rows = rank_tile_communication_contract(plan)

    assert len(rows) == plan.total_ranks
    centre = next(row for row in rows if row["rank"] == 1)
    assert centre["neighbour_ranks"] == {
        "radial_lower": None,
        "radial_upper": 4,
        "toroidal_lower": 0,
        "toroidal_upper": 2,
    }
    assert centre["halo_face_payload_shapes"] == {
        "radial_lower": None,
        "radial_upper": [plan.halo, 2, 4, 3, 2],
        "toroidal_lower": [4, plan.halo, 4, 3, 2],
        "toroidal_upper": [4, plan.halo, 4, 3, 2],
    }
    assert all(row["communication_contract_ready"] for row in rows)


def test_local_decomposed_phase_execution_matches_monolithic_reductions() -> None:
    plan = build_radial_toroidal_decomposition(
        n_radial=12,
        n_toroidal=10,
        n_theta=4,
        n_vpar=3,
        n_mu=2,
        radial_parts=3,
        toroidal_parts=2,
        halo=1,
    )
    state: NDArray[np.float64] = np.sin(
        np.arange(plan.total_owned_phase_cells, dtype=np.float64) / 17.0
    ).reshape(
        plan.n_radial,
        plan.n_toroidal,
        plan.n_theta,
        plan.n_vpar,
        plan.n_mu,
    )

    result = local_decomposed_phase_execution(plan, state)

    assert result.rank_count == plan.total_ranks
    assert result.global_shape == state.shape
    assert result.halo_exchange_pass
    assert result.decomposition_invariant_pass
    assert result.reconstruction_linf_error == 0.0
    assert result.inventory_relative_error <= 1.0e-12
    assert result.free_energy_relative_error <= 1.0e-12
    assert result.parallel_moment_relative_error <= 1.0e-12
    np.testing.assert_allclose(result.local_inventory, float(np.sum(state)))
    np.testing.assert_allclose(result.local_free_energy, float(np.sum(state * state)))


def test_local_multiprocess_rank_tile_execution_matches_monolithic_reductions() -> None:
    plan = build_radial_toroidal_decomposition(
        n_radial=12,
        n_toroidal=8,
        n_theta=4,
        n_vpar=3,
        n_mu=2,
        radial_parts=3,
        toroidal_parts=2,
        halo=1,
    )
    state: NDArray[np.float64] = np.cos(
        np.arange(plan.total_owned_phase_cells, dtype=np.float64) / 19.0
    ).reshape(
        plan.n_radial,
        plan.n_toroidal,
        plan.n_theta,
        plan.n_vpar,
        plan.n_mu,
    )

    result = local_multiprocess_rank_tile_execution(plan, state, max_workers=2)

    assert result.rank_count == plan.total_ranks
    assert result.worker_count == 2
    assert result.unique_worker_process_count >= 1
    assert result.global_shape == state.shape
    assert result.halo_exchange_pass
    assert result.decomposition_invariant_pass
    assert result.reconstruction_linf_error == 0.0
    assert result.inventory_relative_error <= 1.0e-12
    assert result.free_energy_relative_error <= 1.0e-12
    assert result.parallel_moment_relative_error <= 1.0e-12
    assert result.halo_checksum_relative_error <= 1.0e-12
    assert len(result.rank_rows) == plan.total_ranks


def test_production_decomposition_distributed_sidecar_is_schema_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sidecar = tmp_path / "distributed_runs.json"
    sidecar.write_text(
        json.dumps(
            [
                {
                    "rank_count": 1,
                    "wall_time_s": 1.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(DISTRIBUTED_RUNS_ENV, str(sidecar))

    report = run_benchmark()
    manifest = report["distributed_run_acceptance_manifest"]

    assert manifest["status"] == "blocked_incomplete_distributed_measurement_rows"
    assert manifest["candidate_run_count"] == 1
    assert manifest["accepted_run_count"] == 0
    assert manifest["distributed_run_acceptance_ready"] is False
    assert manifest["candidate_rows"][0]["rank_count"] == 1
    assert "parallel_efficiency" in manifest["candidate_rows"][0]["missing_fields"]
    assert "artifact_sha256" in manifest["candidate_rows"][0]["missing_fields"]


@pytest.mark.parametrize(
    ("version", "supported"),
    [
        ("2.4.0", True),
        ("2.4.0rc1", True),
        ("2.5.4", True),
        ("2.10.1", True),
        ("2.3.5", False),
        ("1.26.4", False),
        ("3.0.0", False),
        ("", False),
        ("unknown", False),
    ],
)
def test_numpy_contract_matches_declared_range(version: str, supported: bool) -> None:
    """The runtime NumPy check accepts exactly the declared numpy>=2.4,<3 range."""
    assert decomposition_contract._numpy_version_supported(version) is supported


def test_production_decomposition_contract_is_fail_closed() -> None:
    """The report states what is missing and names no directory of this machine."""
    report = run_benchmark()
    write_reports(report)

    for path in (decomposition_contract.JSON_REPORT, decomposition_contract.MD_REPORT):
        text = path.read_text(encoding="utf-8")
        assert str(ROOT) not in text
        assert str(Path.home()) not in text

    assert report["schema"] == "production-decomposition-contract.v1"
    assert report["contract_pass"] is True
    assert report["communication_contract_ready"] is True
    assert report["local_decomposed_execution_pass"] is True
    assert report["halo_exchange_pass"] is True
    assert report["decomposition_invariant_pass"] is True
    assert report["parallel_moment_invariant_pass"] is True
    assert report["same_physics_decomposition_shape_pass"] is True
    halo_evidence = report["halo_face_integrity_evidence"]
    assert halo_evidence["schema"] == "production-decomposition-halo-face-integrity.v1"
    assert halo_evidence["status"] == "accepted_local_serial_halo_face_integrity"
    assert halo_evidence["case_id"] == "local_cpu_64x32_4x2"
    assert halo_evidence["checked_face_count"] == 20
    assert halo_evidence["max_halo_face_linf_error"] == 0.0
    assert halo_evidence["halo_face_integrity_pass"] is True
    assert halo_evidence["distributed_runtime_halo_exchange_ready"] is False
    assert all(row["face_integrity_pass"] for row in halo_evidence["face_rows"])
    communication_volume = report["distributed_communication_volume_evidence"]
    assert communication_volume["schema"] == "production-decomposition-communication-volume.v1"
    assert communication_volume["status"] == "blocked_missing_distributed_runtime_execution"
    assert communication_volume["distributed_runtime_ready"] is False
    assert communication_volume["halo_dtype"] == "float64"
    assert communication_volume["bytes_per_float64"] == 8
    assert communication_volume["rank_count"] == 32
    assert communication_volume["communicating_face_count"] > 0
    assert communication_volume["total_halo_exchange_bytes_per_step"] > 0
    assert communication_volume["max_rank_halo_exchange_bytes_per_step"] > 0
    assert all(
        row["rank_halo_exchange_bytes_per_step"] >= 0 for row in communication_volume["rank_rows"]
    )
    reciprocal = report["reciprocal_neighbour_graph_evidence"]
    assert reciprocal["schema"] == "production-decomposition-reciprocal-neighbour-graph.v1"
    assert reciprocal["status"] == "accepted_local_reciprocal_neighbour_graph"
    assert reciprocal["reciprocal_neighbour_graph_pass"] is True
    assert reciprocal["rank_count"] == 32
    assert reciprocal["directed_link_count"] == communication_volume["communicating_face_count"]
    assert reciprocal["undirected_link_count"] * 2 == reciprocal["directed_link_count"]
    assert reciprocal["mismatched_link_count"] == 0
    assert reciprocal["max_payload_byte_asymmetry"] == 0
    assert all(row["link_pass"] for row in reciprocal["link_rows"])
    scaling = report["distributed_scaling_gate_evidence"]
    assert scaling["schema"] == "production-decomposition-distributed-scaling-gate.v1"
    assert scaling["status"] == "blocked_missing_distributed_scaling_measurements"
    assert scaling["distributed_scaling_ready"] is False
    assert scaling["measured_run_count"] == 0
    assert scaling["required_rank_counts"] == [1, 2, 4, 8, 16, 32]
    assert scaling["minimum_parallel_efficiency_threshold"] == 0.7
    assert scaling["minimum_weak_scaling_efficiency_threshold"] == 0.8
    assert (
        scaling["estimated_halo_bytes_per_step"]
        == communication_volume["total_halo_exchange_bytes_per_step"]
    )
    assert "MPI" in scaling["blocking_reason"]
    assert "multi-GPU" in scaling["blocking_reason"]
    manifest = report["distributed_run_acceptance_manifest"]
    assert manifest["schema"] == "production-decomposition-distributed-run-acceptance.v1"
    assert manifest["status"] == "blocked_no_distributed_measurement_rows"
    assert manifest["distributed_run_acceptance_ready"] is False
    assert manifest["accepted_run_count"] == 0
    assert manifest["candidate_run_count"] == 0
    assert manifest["required_rank_counts"] == scaling["required_rank_counts"]
    assert manifest["missing_rank_counts"] == scaling["required_rank_counts"]
    assert manifest["estimated_halo_bytes_per_step"] == scaling["estimated_halo_bytes_per_step"]
    assert "hardware_metadata" in manifest["required_fields"]
    assert "wall_time_s" in manifest["required_fields"]
    assert "decomposition_invariant_pass" in manifest["required_fields"]
    shape_evidence = report["same_physics_shape_convergence_evidence"]
    assert shape_evidence["schema"] == "production-decomposition-shape-convergence.v1"
    assert shape_evidence["shape_convergence_pass"] is True
    assert shape_evidence["shape_count"] >= 3
    assert (
        shape_evidence["max_inventory_relative_deviation"]
        <= shape_evidence["relative_reduction_tolerance"]
    )
    assert (
        shape_evidence["max_free_energy_relative_deviation"]
        <= shape_evidence["relative_reduction_tolerance"]
    )
    assert (
        shape_evidence["max_parallel_moment_relative_deviation"]
        <= shape_evidence["relative_reduction_tolerance"]
    )
    assert (
        shape_evidence["max_reconstruction_linf_error"]
        <= shape_evidence["reconstruction_linf_tolerance"]
    )
    assert all(row["shape_convergence_pass"] for row in shape_evidence["shape_rows"])
    assert report["cpu_benchmark_rows"]
    large_grid = report["large_grid_cpu_evidence"]
    assert large_grid["schema"] == "production-decomposition-large-grid-cpu-evidence.v1"
    assert large_grid["status"] == "accepted_local_large_grid_cpu_evidence"
    assert large_grid["large_grid_cpu_benchmark_ready"] is True
    assert large_grid["max_reconstruction_linf_error"] == 0.0
    assert large_grid["max_parallel_moment_relative_error"] <= 1.0e-12
    assert large_grid["rows"][0]["case_id"] == "large_cpu_96x48_6x4"
    assert large_grid["rows"][0]["rank_count"] == 24
    assert large_grid["rows"][0]["owned_phase_cells"] > max(
        row["owned_phase_cells"] for row in report["cpu_benchmark_rows"]
    )
    assert large_grid["rows"][0]["cells_per_second"] > 0.0
    assert "multi-GPU" in large_grid["blocking_reason"]
    multiprocess = report["local_multiprocess_cpu_evidence"]
    assert multiprocess["schema"] == "production-decomposition-local-multiprocess-cpu-evidence.v1"
    assert multiprocess["status"] == "accepted_local_multiprocess_cpu_rank_execution"
    assert multiprocess["local_multiprocess_cpu_execution_ready"] is True
    assert multiprocess["rank_count"] == 8
    assert multiprocess["worker_count"] >= 1
    assert multiprocess["unique_worker_process_count"] >= 1
    assert multiprocess["reconstruction_linf_error"] == 0.0
    assert multiprocess["inventory_relative_error"] <= 1.0e-12
    assert multiprocess["free_energy_relative_error"] <= 1.0e-12
    assert multiprocess["parallel_moment_relative_error"] <= 1.0e-12
    assert multiprocess["halo_checksum_relative_error"] <= 1.0e-12
    assert report["local_multiprocess_cpu_execution_pass"] is True
    dependency_evidence = report["runtime_dependency_evidence"]
    assert dependency_evidence["schema"] == "production-decomposition-runtime-dependencies.v1"
    assert dependency_evidence["numpy_contract_pass"] is True
    rows_by_module = {row["module"]: row for row in dependency_evidence["rows"]}
    assert rows_by_module["numpy"]["required_specifier"] == "numpy>=2.4,<3"
    assert str(rows_by_module["numpy"]["version"]).split(".", 1)[0] == "2"
    assert rows_by_module["mpi4py"]["required_specifier"] == "mpi4py>=4.1"
    assert rows_by_module["cupy"]["required_specifier"] == "cupy-cuda12x>=13.6,<14.0"
    mpi_runtime = report["mpi_runtime_evidence"]
    assert mpi_runtime["schema"] == "production-decomposition-mpi-runtime-evidence.v1"
    assert mpi_runtime["status"] in {
        "accepted_local_mpi_rank_tile_execution",
        "blocked_mpi_launcher_missing",
        "blocked_mpi_runtime_execution_failed",
        "blocked_mpi_runtime_execution_timeout",
        "blocked_mpi_runtime_invariants_failed",
    }
    accepted = mpi_runtime["status"] == "accepted_local_mpi_rank_tile_execution"
    assert mpi_runtime["mpi_runtime_execution_ready"] is accepted
    if mpi_runtime["mpi_runtime_execution_ready"]:
        assert mpi_runtime["rank_count"] == 4
        assert mpi_runtime["topology"] == "radial_toroidal_2d"
        assert mpi_runtime["radial_parts"] == 2
        assert mpi_runtime["toroidal_parts"] == 2
        assert mpi_runtime["min_halo_verified_fraction"] == 1.0
        assert mpi_runtime["reconstruction_linf_error"] == 0.0
        assert mpi_runtime["inventory_relative_error"] <= 1.0e-12
        assert mpi_runtime["free_energy_relative_error"] <= 1.0e-12
        assert mpi_runtime["parallel_moment_relative_error"] <= 1.0e-12
        assert mpi_runtime["halo_exchange_pass"] is True
        for row in mpi_runtime["rank_rows"]:
            assert row["halo_verified_fraction"] == 1.0
            assert set(row["neighbour_ranks"]) == {
                "radial_lower",
                "radial_upper",
                "toroidal_lower",
                "toroidal_upper",
            }
            assert set(row["corner_neighbour_ranks"]) == {
                "radial_lower_toroidal_lower",
                "radial_lower_toroidal_upper",
                "radial_upper_toroidal_lower",
                "radial_upper_toroidal_upper",
            }
    gpu_evidence = report["gpu_rank_tile_evidence"]
    assert gpu_evidence["schema"] == "production-decomposition-gpu-rank-tile-evidence.v1"
    assert gpu_evidence["status"] in {
        "accepted_local_gpu_rank_tile_execution",
        "blocked_cupy_runtime_missing",
        "blocked_cuda_device_query_failed",
        "blocked_no_cuda_devices_visible",
        "blocked_gpu_rank_tile_invariants_failed",
    }
    if gpu_evidence["gpu_rank_tile_execution_ready"]:
        assert gpu_evidence["device_count"] >= 1
        assert gpu_evidence["rank_count"] == 8
        assert gpu_evidence["inventory_relative_error"] <= 1.0e-12
        assert gpu_evidence["free_energy_relative_error"] <= 1.0e-12
        assert gpu_evidence["parallel_moment_relative_error"] <= 1.0e-12
    assert report["hardware_metadata"]["python_version"]
    assert report["reproducible_commands"]
    assert report["production_scale_ready"] is False
    assert report["status"].startswith("blocked_")
    assert report["missing_requirements"]


@pytest.mark.skipif(
    shutil.which("mpiexec") is None and shutil.which("mpirun") is None,
    reason="no MPI launcher is installed",
)
def test_a_failed_mpi_run_shows_its_error_without_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ranks whose Python finds no library stop at once and name no directory.

    The launcher has two places for the four ranks, as on a small machine, and starts
    them all the same.
    """
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "absent"))
    monkeypatch.setenv("OMPI_MCA_orte_set_default_slots", "2")  # Open MPI up to version 4
    monkeypatch.setenv("PRTE_MCA_prte_set_default_slots", "2")  # Open MPI 5

    mpi_runtime = run_benchmark()["mpi_runtime_evidence"]

    assert mpi_runtime["status"] == "blocked_mpi_runtime_execution_failed"
    assert mpi_runtime["mpi_runtime_execution_ready"] is False
    assert mpi_runtime["returncode"] != 0
    assert "PYTHONHOME = 'absent'" in mpi_runtime["blocking_reason"]
    for directory in (tmp_path, ROOT):
        assert str(directory) not in json.dumps(mpi_runtime)


@pytest.mark.skipif(
    shutil.which("mpiexec") is None and shutil.which("mpirun") is None,
    reason="no MPI launcher is installed",
)
def test_an_mpi_run_over_its_time_limit_is_reported_as_one() -> None:
    """The real ranks need longer than this limit and are ended."""
    mpi_runtime = run_benchmark(mpi_limit_s=0.01)["mpi_runtime_evidence"]

    assert mpi_runtime["status"] == "blocked_mpi_runtime_execution_timeout"
    assert mpi_runtime["blocking_reason"] == "mpi_runtime_timeout_after_0.01_s"
    assert mpi_runtime["mpi_runtime_execution_ready"] is False
    assert mpi_runtime["returncode"] is None
    assert mpi_runtime["elapsed_s"] >= 0.01


def test_a_library_is_loaded_from_an_installed_wheel() -> None:
    """The compiled core of the installed NumPy stands in a wheel like the CUDA compiler."""
    spec = importlib.util.find_spec("numpy._core._multiarray_umath")
    assert spec is not None and spec.origin is not None
    library = Path(spec.origin)

    loaded = load_wheel_library("numpy", library.name)

    assert loaded is not None
    assert Path(loaded).samefile(library)
    assert load_wheel_library("numpy", "no-such-library.so") is None
    assert load_wheel_library("scpn-no-such-distribution", library.name) is None
