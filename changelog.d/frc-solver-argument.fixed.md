<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

`solve_frc_equilibrium(solver="rust")` calls the compiled extension. Before, the argument was ignored and every result came from the NumPy closed form; a missing extension or an unknown name is an error now. The two implementations agree to rounding. The tools that train FRC surrogates no longer ask for the extension, so their results stay the ones they always had. The local MAST digest reports the mean force-balance residual; the residual it named before was always zero.
