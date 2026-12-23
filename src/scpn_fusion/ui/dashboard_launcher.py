# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — Dashboard Launcher
"""Launch the Streamlit dashboard with fixed security options.

The options stand on the command line, where Streamlit gives them precedence
over every configuration file and environment variable. Address and port stay
open to both.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_SECURITY_OPTIONS = (
    "--global.developmentMode=false",
    "--browser.gatherUsageStats=false",
    "--server.headless=true",
    "--server.enableCORS=true",
    "--server.enableXsrfProtection=true",
)


def _build_streamlit_command() -> list[str]:
    """Build the Streamlit CLI command for this app."""
    server_path = Path(__file__).resolve().with_name("server.py")
    return [sys.executable, "-m", "streamlit", "run", *_SECURITY_OPTIONS, str(server_path)]


def main() -> int:
    """Run Streamlit until it ends.

    Returns
    -------
        The subprocess exit code from Streamlit.
    """
    return int(subprocess.call(_build_streamlit_command()))


if __name__ == "__main__":
    raise SystemExit(main())
