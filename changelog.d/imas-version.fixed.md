<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The IMAS equilibrium export names the version of the package that wrote it; it said 2.0.0 whatever the version was. `schemas/imas_equilibrium_v3.json` and the schema of the controller artefact follow JSON Schema 2020-12, and the first one names every field that the export writes. The `studio` extra asks for the released scpn-studio-platform 0.11.4 and no longer admits a pre-release. Its tests run with that release and its lock, and no longer with a commit of the platform's repository, and hold the package to complete coverage.
