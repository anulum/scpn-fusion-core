-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Commercial license available
-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
-- © Code 2020–2026 Miroslav Šotek. All rights reserved.
-- ORCID: 0009-0009-3560-0851
-- Contact: www.anulum.li | protoscience@anulum.li
-- SCPN Fusion Core — Axioms behind the solver, controller and network proofs
import AxiomCheck
import PIDBoundedOutput
import PetriTokenBoundedness
import SCPNFusionSolvers
import SCPNFusionSolvers.CSV
import SNNReachabilityPreservation
import SafetyProof

run_cmd requireLeanAxiomsOnly [
  `PIDBoundedOutput, `PetriTokenBoundedness, `SCPNFusionSolvers, `SCPNFusionSolvers.CSV,
  `SCPNFusionSolvers.PhysicalCase, `SNNReachabilityPreservation, `SafetyProof]
