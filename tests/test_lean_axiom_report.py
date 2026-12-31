# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Lean axiom report tests
"""Tests that no proof file is missing from the report of the axioms.

The report itself runs inside the Lean build. These tests hold what the build
cannot see: a proof file that nobody handed to it.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / "scpn-fusion-lean"
REPORTS = ("AxiomReport.lean", "InterlockAxiomReport.lean")
THEOREM = re.compile(
    r"(?m)^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s"
)


def _module(path: Path) -> str:
    """Return the module name of a Lean file of the package."""
    return ".".join(path.relative_to(LEAN).with_suffix("").parts)


def test_every_file_with_a_theorem_is_asked_for_its_axioms() -> None:
    """A theorem outside the reports could rest on an assumption of its own."""
    sources = [
        path
        for path in LEAN.rglob("*.lean")
        if not {".lake", "docbuild"} & set(path.relative_to(LEAN).parts)
    ]
    proving = {
        _module(path) for path in sources if THEOREM.search(path.read_text(encoding="utf-8"))
    }
    asked = {
        name
        for report in REPORTS
        for name in re.findall(r"`([\w.]+)", (LEAN / report).read_text(encoding="utf-8"))
    }
    assert len(proving) >= 5
    assert proving <= asked


def test_the_build_ends_at_a_warning_and_makes_the_reports() -> None:
    """Lean only warns about an unfinished proof, so a warning has to count."""
    lakefile = (LEAN / "lakefile.lean").read_text(encoding="utf-8")
    assert "leanOptions := #[⟨`warningAsError, true⟩]" in lakefile
    for report in REPORTS:
        assert f"@[default_target]\nlean_lib {Path(report).stem} where" in lakefile
    workflow = ROOT / ".github" / "workflows" / "ci-lean-safety-proofs.yml"
    assert re.search(r"(?m)^\s+lake build --wfail$", workflow.read_text(encoding="utf-8"))
