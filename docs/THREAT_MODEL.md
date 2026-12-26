<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Fusion Core — threat model
-->

# Threat model

SCPN Fusion Core computes equilibria, transport, stability and control for fusion
plasmas. It is a library with a command line, a dashboard and one WebSocket stream.
It drives no plant: no module opens a serial line, a field bus or a control network.
This page says what an attacker could want, where foreign data enters, and what
stands in the way. [`SECURITY.md`](../SECURITY.md) names the supported releases and
how to report a vulnerability. A change that adds a way in revises this page.

## Assets

| Asset | Why it matters |
| --- | --- |
| Results and the evidence under `validation/reports/` | a claim must follow from the inputs a reader sees |
| Readers of configurations, equilibria, machine data and model weights | the only way foreign bytes reach a computation |
| The machine that runs the package | native code, a compiler call and child processes run with the rights of the caller |
| Release files on PyPI and GitHub | code that others install |
| The phase stream and the dashboard | the two parts that listen on a network port |
| Workflows and their tokens | hosted execution, with write rights in a few jobs |

## Who is trusted

- **The caller** chooses modules, paths and environment variables and is trusted.
- **The producer of a file** is not. A reader returns checked data or raises.
- **A network client** of the stream or the dashboard is not, until it has shown the
  token where one is set.
- **Upstream projects** are trusted at the version that a lock or a commit digest
  names, not at whatever is newest.

## Ways in and what stands there

| Way in | What could happen | What stands there |
| --- | --- | --- |
| Configuration JSON, G-EQDSK, IMAS JSON | exhausted memory, wrong shapes, values that are no numbers | 10 MiB limit before parsing; limits on grid, contour, nesting depth and list length; finite numbers only; a fuzz harness for each |
| NumPy archives | code hidden in pickled objects | every `np.load` in the package, the tools and the validation programs passes `allow_pickle=False` |
| Torch checkpoints | code hidden in pickled objects | `weights_only=True` without a way around it, an allow-list of suffixes, a 128 MiB limit, an optional list of accepted digests |
| Pickled machine descriptions of FreeGSNKE | code hidden in pickled objects | two development programs read them, one through an unpickler that knows only NumPy arrays, one only from a checkout at the pinned upstream commit; the package reads none |
| Native solver library | foreign code in the process | loaded only when its SHA-256 matches the environment, a manifest or a sidecar; an explicit path must be absolute and no link |
| Compiling the C++ solver | foreign source or compiler | off unless `SCPN_ALLOW_NATIVE_BUILD=1`; only the bundled source, a compiler from the system path, a fixed command and a small environment |
| Child processes (modes of the command line, TORAX, Git) | an injected command, a process that never ends | argument lists without a shell; time limits for the modes, the TORAX worker and the native build; that worker is stopped with its group and its result is checked against its digests |
| Phase stream | reading frames, changing the monitor, stopping it | loopback unless a token is set; frames and commands only after the token; an empty token is none; limits on rate, value and seed; a client that does not read misses frames and is disconnected; TLS 1.2 or newer with forward secrecy on request |
| Dashboard | scripts in the page, requests from other sites | Content-Security-Policy and three more headers on every answer; CORS and XSRF protection set where no configuration file can switch them off |
| Container | escape, changes to the host | an unprivileged user, a read-only file system, no capabilities, a system-call filter |
| Dependencies | a known fault, an exchanged file | locks with digests; OSV on every lock, pip-audit on the build environment, cargo-audit on the native workspace; an accepted advisory has a reason and an end date, after which the scan fails |
| Workflows | a stolen token, a changed action | actions pinned to commits; read rights by default; publication through OpenID Connect from a protected environment, without a stored password |

## What remains

- **A sidecar proves integrity, not origin.** Whoever can replace the native library
  can replace the `.sha256` file beside it. Use the environment variable or a
  manifest kept elsewhere when the directory is not under your control.
- **A client with the token may stop the stream.** The token gives every right; there
  are no roles.
- **The dashboard has no login.** Keep it on loopback or put an authenticating proxy
  before it.
- **`app.py` started on its own** answers without the security headers; use
  `scpn-dashboard` or the container.
- **No outside audit** has been completed.
- **No safety function.** Proofs and tests here concern the stated models. Nothing in
  this repository is qualified to protect people or equipment.
