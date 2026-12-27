<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

`rust-toolchain.toml` names the Rust release that builds and checks the native code: 1.101.0
with rustfmt, Clippy and the sources of the standard library. The hosted jobs and the
development container install the same release; before, the jobs took the newest one of
the day. The fuzzing job keeps nightly and the RustBCA build keeps 1.98.1.
