<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

The export of a G-EQDSK equilibrium to IMAS follows Data Dictionary 3: the flux is the whole one in Wb with the signs of COCOS 11, the flux map is stored as `[R, Z]`, the profiles stand on the flux from the axis to the boundary, the vacuum field stands beside the time slices, and p' and F F' are written too. Until now the flux kept the unit and signs of its source, the map was turned, and `profiles_1d.psi` was a cut through the map. `geqdsk_to_imas_equilibrium` needs `source_cocos` and `imas_equilibrium_to_geqdsk` needs `target_cocos`; a stated convention that the field contradicts is refused. A file names the release of the dictionary, and `schemas/imas_equilibrium_v3.json` asks for it. Files of version 4.1.0 and older are read only by `legacy_imas_equilibrium_to_geqdsk`. The bridge to OMAS writes the vacuum field to its place, which OMAS refused before, and carries the flux map as well.
