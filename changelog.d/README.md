<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragments
-->

# Change fragments

Every change that a reader of the repository can notice adds one file here,
named `<short-name>.<type>.md`. The type is `added`, `changed`, `fixed`,
`removed` or `security`. It starts with the ownership header, as this one
does; the template leaves it out of the changelog. Write one or two sentences
about the effect.

`make changelog` shows the result. At a release the fragments are merged into
[`CHANGELOG.md`](../CHANGELOG.md) and removed.
