<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The Spitzer resistivity of the pulsed Hall-MHD carrier (Python and Rust) and of the reduced Hall-MHD model used a coefficient for a temperature in keV with a temperature in eV. The first was too small by a factor of about 62,000, the second by about 32,000. The carrier now uses the transverse coefficient of the pulsed compression, `1.03e-4 * Z * lnLambda / T_e[eV]^(3/2)` ohm metre, as its documentation already said; the reduced model converts the temperature. Results of `hall_mhd_pulsed` with a cold plasma or a high current change. The carrier has the defect from 3.9.9 to 4.1.0, the reduced model from 2.0.0 to 4.1.0. The tests compare the magnitude with the electron collision time and not with the function itself.
