# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — dashboard image

# The native library. The image of maturin brings Rust and CPython; both are
# fixed by its digest, and the crates by Cargo.lock.
FROM ghcr.io/pyo3/maturin:v1.17.0@sha256:6e723130120ea0835868c53a3f216dd9bc89c95a5c9a90a3cb9377a08b6613cc AS native
COPY scpn-fusion-rs/ /io/scpn-fusion-rs/
RUN ["maturin", "build", "--release", "--locked", "--interpreter", "python3.12", \
     "--manifest-path", "/io/scpn-fusion-rs/crates/fusion-python/Cargo.toml", "--out", "/wheels"]

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS interpreter

# The package. Its build back end comes from a lock with hashes, not from the
# isolated environment that pip would fill from the index.
FROM interpreter AS package
WORKDIR /source
COPY requirements/gpu-bootstrap.txt requirements/
RUN pip install --no-cache-dir --require-hashes -r requirements/gpu-bootstrap.txt
COPY . .
RUN pip wheel --no-cache-dir --no-deps --no-build-isolation --wheel-dir /wheels .

FROM interpreter AS runtime
# INSTALL_DEV=1 installs the tools of the test suite instead of the dashboard;
# the tests themselves come with the checkout that is mounted at /app.
ARG INSTALL_DEV=0
WORKDIR /app

COPY requirements/ci-py312.txt requirements/dashboard.txt requirements/
RUN if [ "$INSTALL_DEV" = "1" ]; then lock=ci-py312; else lock=dashboard; fi \
    && pip install --no-cache-dir --require-hashes -r "requirements/$lock.txt"

COPY --from=native /wheels/ /wheels/
COPY --from=package /wheels/ /wheels/
COPY . .
RUN pip install --no-cache-dir --no-deps /wheels/*.whl \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && install -d -o 10001 -g 10001 artifacts

# The process owns only artifacts/ and its home directory.
USER 10001

ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]

CMD ["streamlit", "run", "src/scpn_fusion/ui/server.py", "--server.address=0.0.0.0", \
     "--server.enableCORS=true", "--server.enableXsrfProtection=true"]
