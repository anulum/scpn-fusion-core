-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Commercial license available
-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
-- © Code 2020–2026 Miroslav Šotek. All rights reserved.
-- ORCID: 0009-0009-3560-0851
-- Contact: www.anulum.li | protoscience@anulum.li
-- SCPN Fusion Core — Question for the axioms behind a proof
import Lean.Elab.Command
import Lean.Util.CollectAxioms

/-- Ends the build when a theorem of the named modules rests on anything but the
three axioms of Lean itself, or when one of them states an axiom of its own. The
compiler is asked for every theorem, so a new theorem needs no entry. A module
that is not imported ends the build as well, and so does a list without a theorem. -/
def requireLeanAxiomsOnly (modules : List Lean.Name) : Lean.Elab.Command.CommandElabM Unit := do
  let env ← Lean.getEnv
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for home in modules do
    unless env.header.moduleNames.contains home do
      throwError "{home} is not imported"
  let mut proved := 0
  for (name, info) in env.constants.map₁.toList do
    let some index := env.getModuleIdxFor? name | continue
    let home := env.header.moduleNames[index.toNat]!
    unless modules.contains home do continue
    if let .axiomInfo _ := info then
      throwError "{home} states an axiom: {name}"
    if let .thmInfo _ := info then
      proved := proved + 1
      for used in ← Lean.collectAxioms name do
        unless allowed.contains used do
          throwError "{name} rests on {used}"
  if proved == 0 then
    throwError "no theorem was found"
  Lean.logInfo m!"{proved} theorems rest on Lean's three axioms alone"
