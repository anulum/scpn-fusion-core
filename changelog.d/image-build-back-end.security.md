<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The container image builds the package with `setuptools` and `wheel` from
`requirements/gpu-bootstrap.txt`, which holds their hashes. Before, `pip install .`
fetched them from the index without a check. The final stage installs finished wheels only.
