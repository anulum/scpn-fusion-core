<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The locks of the documentation and build lanes no longer hold bleach and webencodings. Nothing there needs them since nbconvert 7.18, and bleach 6.4.0 has a public advisory without a repaired release (GHSA-g75f-g53v-794x, slow search for e-mail addresses). The package itself never used them.
