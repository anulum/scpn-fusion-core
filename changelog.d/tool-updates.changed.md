<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The checks and builds use the newest releases of their tools of 28 December 2026:
ruff 0.17.8, mypy 2.5.0, uv 0.14.0, maturin 1.17.3, hadolint 2.20.0, OSV-Scanner
2.8.1, Semgrep 1.190.0 and Go 1.27.5, with CPython 3.12.16 where one interpreter is
fixed. The locks are generated anew; JAX stays below 0.8, as the package declares.
