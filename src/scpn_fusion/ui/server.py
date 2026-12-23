# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
"""Server of the dashboard: the Streamlit app behind the security headers.

``streamlit run`` finds the ASGI application ``app`` in this file. The headers
belong to the server, so ``app.py`` started on its own answers without them.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from starlette.middleware import Middleware

from scpn_fusion.ui.security_headers import SecurityHeadersMiddleware

app = st.App(
    Path(__file__).with_name("app.py"),
    middleware=[Middleware(SecurityHeadersMiddleware)],
)
