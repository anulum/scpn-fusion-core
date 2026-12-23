# NOTICE — Licensing & Commercial Use

© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
Contact: [www.anulum.li](https://www.anulum.li) | <protoscience@anulum.li>

## Dual Licensing

SCPN Fusion Core is available under two license options:

### Open Source — AGPL-3.0-or-later

The full source code is licensed under the
[GNU Affero General Public License v3.0](LICENSE). Under AGPL-3.0:

- You may use, modify, and distribute SCPN Fusion Core freely.
- If you run a modified version as a network service, you must make
  your source code available to users of that service.
- All derivative works must also be licensed under AGPL-3.0.

### Commercial License

A proprietary license is available for organisations that:

- Cannot comply with AGPL-3.0 copyleft requirements
- Need to embed SCPN Fusion Core in closed-source products
- Require SLA-backed support, indemnification, or custom builds

Contact [protoscience@anulum.li](mailto:protoscience@anulum.li) for terms.

## AGPL-3.0 Boundary Clarification

| Use Case | License Required |
| ---------- | ----------------- |
| Academic research with published results | AGPL-3.0 (free) |
| Internal simulation not exposed as a service | AGPL-3.0 (free) |
| SaaS / cloud service using SCPN Fusion Core | AGPL-3.0 (must release source) **or** Commercial |
| Embedded in closed-source product | Commercial |
| Rust crate bindings in proprietary code | Commercial |

## Third-Party Components

| Component | License | Location |
| ----------- | --------- | ---------- |
| NumPy | BSD-3-Clause | runtime dependency |
| SciPy | BSD-3-Clause | runtime dependency |
| Pandas | BSD-3-Clause | runtime dependency |
| Matplotlib | PSF-based | runtime dependency |
| JAX | Apache-2.0 | optional ML dependency |
| PyO3 | MIT/Apache-2.0 | Rust engine binding |

The compiled wheels of `scpn-fusion-rs` contain code of further Rust crates.
`scpn-fusion-rs/crates/fusion-python/licenses/THIRD-PARTY-RUST.txt` names each
one with its version and carries its copyright and licence texts; the wheels ship
that file.

## Reference Data in the Package

Some reference data in the Python package have terms of their own. `REUSE.toml`
names every file, and `validation/reference_data/provenance_manifest.json`
records its origin and citation.

| Files | License | Origin |
| ----- | ------- | ------ |
| `validation/reference_data/sparc/` | MIT, © 2022 aqkuang | [cfs-energy/SPARCPublic](https://github.com/cfs-energy/SPARCPublic); notice in `validation/reference_data/sparc/LICENSE` |
| Published summaries, digitised subsets and solver outputs | `LicenseRef-citation-required` | the authors named in the provenance manifest |
| Synthetic shots and configurations | `LicenseRef-synthetic-v1` | made by this project |

The HTML exports in `docs/notebooks/` also contain styles of JupyterLab and
PhosphorJS under BSD-3-Clause. They are not part of the package.

See `sbom.json` (attached to each GitHub Release) for the full software
bill of materials.

## Text and data mining reservation

The rightsholder, Miroslav Šotek (ANULUM), expressly reserves the use of the
works in this repository for text and data mining, including the collection of
this content for, and its use in, training, fine-tuning or evaluating machine
learning and artificial intelligence models, in accordance with Article 4(3) of
Directive (EU) 2019/790 and the national provisions transposing it.

No permission for such use has been granted beyond what the licence in
`LICENSE` grants. This reservation does not change that licence: uses the
licence permits remain permitted on its terms, including its attribution and
share-alike conditions.

Reservation made on 2026-10-19. Requests for permission: contact the
rightsholder through the contact listed in this repository.
