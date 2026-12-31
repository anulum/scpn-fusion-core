<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The JAX gyrokinetic solver returned an invalid derivative of the Bessel function J0 at small arguments when JAX ran in single precision, its default. The derivative is finite in both precisions now; the values, and every result in double precision, stay the same.
