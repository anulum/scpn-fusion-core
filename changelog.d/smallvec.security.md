<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — change fragment
-->

smallvec is 1.16.8 in the lock of the native crates and in the pinned lock of the optional RustBCA reference. Older releases could leave a pointer to freed memory after a panic in `insert_many`, and let a drained iterator cross threads that its elements may not cross. The published library links the crate only with the optional feature `gpu`. The RustBCA reference returns the same numbers with both releases.
