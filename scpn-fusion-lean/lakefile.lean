/-
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — Lean Solver Package
-/
import Lake
open Lake DSL

package «scpn-fusion-lean» where
  version := v!"0.1.0"
  -- A warning ends the build: Lean only warns about an unfinished proof.
  leanOptions := #[⟨`warningAsError, true⟩]

-- Every proof library is a default target so a bare `lake build` (the CI gate)
-- type-checks the entire contract surface, not only the modules imported by the
-- executable.
@[default_target]
lean_lib SCPNFusionSolvers where

@[default_target]
lean_lib SafetyProof where

@[default_target]
lean_lib PIDBoundedOutput where

@[default_target]
lean_lib SNNReachabilityPreservation where

@[default_target]
lean_lib PetriTokenBoundedness where

@[default_target]
lean_lib InterlockReplayInvariance where

@[default_target]
lean_exe gs_picard_csv where
  root := `Main

/-- Native public physical-case corpus and numerical failure regression runner. -/
lean_exe case_contract where
  root := `CaseContract

/-- Native finite binary64 CSV serialization and round-trip regression runner. -/
lean_exe csv_contract where
  root := `CSVContract
-- The two reports ask every theorem for its axioms while they are built.
lean_lib AxiomCheck where

@[default_target]
lean_lib AxiomReport where

@[default_target]
lean_lib InterlockAxiomReport where
