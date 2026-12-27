<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The state of `solve_frc_equilibrium` has a new field `solution_kind`, which is `closed_form`, in Python and in the compiled extension. `converged` and `residual` are deprecated: they keep their values, but a closed form has nothing that could converge. The field is given by name and has no default: code that builds a state itself names it, former calls with positional arguments and results of an older extension are refused. `max_iter` is deprecated for the same reason and has never had an effect. New FRC benchmark and acceptance reports carry the field and a new schema version; the stored ones stay as they are until they are measured again.
