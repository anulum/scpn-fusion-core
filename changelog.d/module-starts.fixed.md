<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

`python -m scpn_fusion.core.force_balance`, `rf_heating`, `stability_analyzer` and
`wdm_engine`, and with them `scpn-fusion heating` and `scpn-fusion wdm`, find their
reactor configuration from any directory. Before, each of them looked for a folder of
the author's machine and stopped. `ForceBalanceSolver.save_config` without a path writes
to `iter_force_balanced.json` below the artifact root, as the other generated files do,
and no longer over the reference file of that name in `validation/`.
