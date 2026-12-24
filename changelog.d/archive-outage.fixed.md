<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The acquisition of the complete FAIR-MAST magnetic archive gave up after three attempts within minutes when the archive service did not answer, and some failures of the connection ended it at once. It now repeats its calls with pauses that grow to a minute, for up to `--outage-seconds` (300 by default, 900 in the workflow), while an object with other content is still refused after `--attempts` downloads. The tests run it against an HTTP service of their own.
