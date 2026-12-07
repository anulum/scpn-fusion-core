# Validation Reference Data

Public and design reference data for cross-validating SCPN Fusion Core
simulation outputs against real tokamak parameters.

## Datasets

`provenance_manifest.json` is the machine-readable source-of-truth for
benchmark reference curation. GEQDSK/EQDSK equilibrium rows declare whether a
case is a public EFIT gate or a synthetic diagnostic proxy, plus the expected
solver contract and source convention. Public SPARC equilibrium rows are gate
references; synthetic DIII-D/JET equilibrium rows are diagnostic-only proxies.

`python tools/generate_reference_data_provenance_manifest.py --check` fails
when any tracked file's size or sha256 differs from the manifest, as well as
when files are added or missing. Text line endings are normalised, and a Git
LFS pointer is fingerprinted by the content size and sha256 it records, so
checkouts with and without LFS content give the same manifest.

### SPARC (Commonwealth Fusion Systems)

Equilibrium files from the [SPARCPublic](https://github.com/cfs-energy/SPARCPublic)
repository. SPARC is a compact, high-field (B = 12.2 T) tokamak under construction
by CFS, designed to achieve Q > 2 in D-T plasmas.

| File | Description | Grid | I_p (MA) | B_T (T) |
| ------ | ------------- | ------ | ---------- | --------- |
| `lmode_vv.geqdsk` | L-mode lower single-null, vertical-vertical divertor | 129x129 | 8.5 | 12.2 |
| `lmode_vh.geqdsk` | L-mode lower single-null, vertical-horizontal divertor | 129x129 | 8.5 | 12.2 |
| `lmode_hv.geqdsk` | L-mode lower single-null, horizontal-vertical divertor | 129x129 | 8.5 | 12.2 |
| `sparc_1300.eqdsk` | EQ library entry 1300 (low current, 0.2 MA) | 61x129 | 0.2 | 12.2 |
| `sparc_1305.eqdsk` | EQ library entry 1305 | 61x129 | — | 12.2 |
| `sparc_1310.eqdsk` | EQ library entry 1310 | 61x129 | — | 12.2 |
| `sparc_1315.eqdsk` | EQ library entry 1315 | 61x129 | — | 12.2 |
| `sparc_1349.eqdsk` | EQ library entry 1349 (full current, 8.0 MA) | 61x129 | 8.0 | 12.2 |
| `device_description.json` | IMAS-format device description (coils, wall) | — | — | — |
| `prd_popcon.csv` | Primary Reference Discharge POPCON data | — | — | — |

**License:** See <https://github.com/cfs-energy/SPARCPublic> for terms.

### Curated H-Mode Confinement Table

Repository-curated H-mode confinement rows, 53 shots across 24 tokamaks and
design points. Each row cites its own paper in the `source` column; the rows
are not drawn from the ITPA global H-mode confinement database.

| File | Description |
| --- | --- |
| `hmode_confinement.csv` | Machine parameters and measured τ_E for 53 shots |
| `ipb98y2_coefficients.json` | IPB98(y,2) scaling law coefficients and uncertainties |

**Source:** per-row papers in the `source` column of `hmode_confinement.csv`.
For the ITPA global database itself see Verdoolaege et al., Nuclear Fusion 61
(2021) 076006.

### ITER Configurations (existing)

Four ITER-scale validation configurations with different coil current optimisations:

| File | Description |
| ------ | ------------- |
| `../iter_validated_config.json` | Human-designed baseline (I_p = 15 MA) |
| `../iter_analytic_config.json` | Analytically optimised coil currents |
| `../iter_force_balanced.json` | Newton-Raphson force-balanced equilibrium |
| `../iter_genetic_config.json` | Genetic algorithm optimised |

### Public FRC performance references

`frc_public/c2u_optometrist_positive_heating_shots.csv` contains the public
C-2U positive-net-heating supplementary shot table from Baltz et al.,
Scientific Reports 7, 6425 (2017), DOI `10.1038/s41598-017-06645-7`.

This table is a bounded public FRC performance reference. It is not Slough 2011
Fig. 5 trajectory data and must not be used as pulsed-compression trajectory
parity evidence.

`full_fidelity_public_artifacts/frc_reference_papers_manifest.json` records FRC
paper-acquisition provenance. It records the downloaded open-access Baltz 2017
and Romero 2018 Nature-family PDFs, the Baltz supplementary CSV, the open PPPL
Belova tilt-stability report, and blocked publisher probes for Steinhauer 2011,
Ono 1997, Belova 2001, and Slough 2011. These papers are reference evidence
only. They do not close the Steinhauer rotating-BVP closure, Ono/Belova
digitised parity gates, or Slough 2011 Fig. 5 trajectory-data gate.

## Usage

```python
from scpn_fusion.core.eqdsk import read_geqdsk

eq = read_geqdsk("validation/reference_data/sparc/lmode_vv.geqdsk")
print(f"R_axis = {eq.rmaxis:.3f} m, B_T = {eq.bcentr:.2f} T")
print(f"ψ(R,Z) shape: {eq.psirz.shape}")
```
