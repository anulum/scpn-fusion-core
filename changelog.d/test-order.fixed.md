<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The tests of the JAX models enable 64-bit numbers themselves, so each file passes
alone and in any order. The controller tests run the controller itself, and the
comparison of the two linear solvers rests on 400 samples instead of 40.

The test of the fixed-reference diagnostic leaned on the precision that another test had
set, and the hosted run left it out. It now sets the precision itself, holds that the
diagnostic refuses an equilibrium other than the bound one, and checks the committed
report; the hosted run contains it. The test of an interrupted program no longer depends
on how its shell started it.
