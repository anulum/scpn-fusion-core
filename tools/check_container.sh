#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — build and start check of the dashboard container
#
# Starts the image as docker-compose.yml describes it, waits until the server
# answers, asks for its page, runs the dashboard script once inside and compares the
# licence notices of the installed native library with those of the checkout. Then it
# builds the image with the test tools and runs a test of the mounted checkout.
# Usage: tools/check_container.sh [<compose override file>...]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
files=(--file docker-compose.yml)
for override in "$@"; do
  files+=(--file "$override")
done
compose() { docker compose "${files[@]}" "$@"; }

stop() {
  status=$?
  if [ "$status" -ne 0 ]; then
    compose logs --tail 50 fusion || echo "the container left no log" >&2
  fi
  compose down --volumes
  exit "$status"
}
trap stop EXIT

compose up --detach --build --wait --wait-timeout 180

compose exec -T fusion python - <<'PY'
"""Check the running dashboard from inside its container."""

import importlib.metadata
import os
import pathlib
import urllib.request

import scpn_fusion_rs
from streamlit.testing.v1 import AppTest

from scpn_fusion.ui.security_headers import SECURITY_HEADERS

assert os.getuid() == 10001, "the dashboard does not run as the unprivileged user"
with urllib.request.urlopen("http://127.0.0.1:8501/", timeout=30) as response:
    assert response.status == 200
    missing = [name for name, value in SECURITY_HEADERS.items() if response.headers[name] != value]
assert not missing, f"headers without the policy's value: {missing}"

app = AppTest.from_file("src/scpn_fusion/ui/app.py", default_timeout=300).run()
assert not app.exception, [error.value for error in app.exception]
assert app.tabs, "the dashboard shows no tab"

try:
    pathlib.Path("/app/written").touch()
except OSError:
    pass
else:
    raise AssertionError("the root file system is writable")

for name in ("AGPL-3.0-or-later.txt", "THIRD-PARTY-RUST.txt"):
    installed = importlib.metadata.distribution("scpn-fusion-rs").read_text(f"licenses/licenses/{name}")
    source = pathlib.Path("scpn-fusion-rs/crates/fusion-python/licenses", name)
    assert installed == source.read_text(encoding="utf-8"), f"the native library lacks {name}"

native = pathlib.Path(scpn_fusion_rs.__file__).parent
print("dashboard", importlib.metadata.version("scpn-fusion"), "native library", native)
PY

docker buildx build --load --build-arg INSTALL_DEV=1 --tag scpn-fusion-core:dev .
docker run --rm --network none --volume "$PWD:/app:ro" scpn-fusion-core:dev \
  python -m pytest -q -p no:cacheprovider tests/test_container_image.py
