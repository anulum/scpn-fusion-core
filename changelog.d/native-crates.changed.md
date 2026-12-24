<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The native library uses the newest releases of its crates of 24 December 2026,
among them ndarray 0.17.2, ndarray-npy 0.11.0, rand 0.10.5, wgpu 31.0.1, PyO3 0.30.1
and zip 9.10.1. A fixed seed gives the same real and normal numbers as before. Only
the trigger step that the Rust tier of `simulate_tearing_mode` draws for a seeded
disruptive shot is another one; its distribution is unchanged.
