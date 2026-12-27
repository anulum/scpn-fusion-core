<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The minimal requirements profile names `requests` and takes `pydantic` from 2.4, as the
package metadata do. An installation from this profile lacked `requests`. The hosted
installation runs `pip check` after each profile, and a test compares the profile with
the metadata.
