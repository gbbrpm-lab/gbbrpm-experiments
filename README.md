# GBBRPM Experiment & Benchmark Package

Reproducible experiment, benchmark, and publication-artifact pipeline for the
**Graph-Based Bounded Risk Propagation Model (GBBRPM)** and **Two-Stage
Deterministic Certified Top-$k$ Screening** on Directed Acyclic Graphs (DAGs).

## Release & Protocol Provenance

| Release / Tag | Commit | Role & Guarantee |
| --- | --- | --- |
| `v2.0.0-protocol-freeze` | `0b986e4` | Pre-registered freeze of the core `gbbrpm` package, CSR/MC/exact solvers, scenario generators, seeds, comparators, metrics, `requirements-lock-v2.0.0.txt`, and `1,304` development controls **prior to held-out execution** (`eval_seeds_evaluated = 0`). Verified by `35/35` tracked SHA-256 hashes in [`results/protocol_freeze/protocol_freeze_manifest_v2.0.0.json`](results/protocol_freeze/protocol_freeze_manifest_v2.0.0.json) (`sha256=4768993e2f1b8dc6e75745d44dd8c68a92081d78e0430800f4539c4d5521e0bc`). |
| `v2.0.0-heldout-eval` | `76ae58c` | Execution of the frozen held-out benchmark (`4,316` primary scenarios / `88.86B` edge-trials, `48` independent $10^6$-trial precision audits, `158` scalability benchmarks, `115` non-pooled real-domain runs) and dual-target Thesis/Elsevier LaTeX tables & figures hashed in [`results/paper_v2/paper_v2_manifest.json`](results/paper_v2/paper_v2_manifest.json). |
| `v2.0.1` (post-freeze hygiene) | *current* | Strictly non-frozen maintenance update (**zero mutations** to the `35` frozen files or any frozen result CSV/JSON; `v2.0.0-protocol-freeze` remains `35/35 PASS`): Windows/Linux CRLF/LF manifest test parity (`88/88` pytest), POSIX paths in legacy manifest generation, [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), one-command verifier [`scripts/verify_reproduction.py`](scripts/verify_reproduction.py), and Zenodo-ready [`CITATION.cff`](CITATION.cff). |

## Quick-Start Verification (Clean Venv)

For full environment, runtime, and cross-platform reproduction instructions, see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) and
[`docs/PROTOCOL_FREEZE_v2.0.0.md`](docs/PROTOCOL_FREEZE_v2.0.0.md).

### Windows PowerShell 5.1

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-lock-v2.0.0.txt
pip install --no-deps -e .
python scripts/verify_reproduction.py
```

### Linux / macOS (bash)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-lock-v2.0.0.txt
pip install --no-deps -e .
python scripts/verify_reproduction.py
```

`scripts/verify_reproduction.py` runs four automated gates in one command:
1. Protocol freeze immutability (`python scripts/build_protocol_freeze_manifest.py --verify`, **`35/35 PASS`**).
2. `results/paper_v2/paper_v2_manifest.json` full inventory & SHA-256 parity (`16` inputs + `32` figures + `14` LaTeX tables).
3. Privacy guardrail (`0` restricted DPWH/Caltech files in `git ls-files`).
4. Full test suite (`pytest`, **`88/88 PASS`**).

### Full End-to-End v2.0.0 Benchmark Reproduction (~6.6 min on 8 Workers)

```powershell
python scripts/run_dev_pilot.py --controls-only
python scripts/run_heldout_eval.py --workers 8
python scripts/run_scalability_v2.py
python scripts/run_domain_cases_v2.py
python scripts/generate_paper_outputs.py --target all
```

> **Note:** `run_domain_cases_v2.py` and `generate_paper_outputs.py` write
> relative to the repository root, and DPWH/Caltech private inputs are excluded
> from public redistribution (see [Data Privacy & Redistribution Boundary](#data-privacy--redistribution-boundary)).
> See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for isolated-copy execution
> and exact deterministic parity tolerances.

## Verified v2.0.0 Headline Results

Every metric below is frozen under `v2.0.0-heldout-eval` and independently
replicated in a clean Python 3.13 virtual environment (`0.000e+00` max diff
across all `778` scientific columns of all `9` reproduced CSVs; `<= 1.421e-14`
[1 ULP] across `72,997` scientific JSON leaves):

| Benchmark Dimension | Verified Result |
| --- | --- |
| **Hard Soundness Assertions** (`4,316` primary + `48` $10^6$-trial audits + `115` domain runs) | **`0`** bracket violations ($M_j \le T_j \le \pi_j \le R_j \le H_j$), **`0`** Abbe violations, **`0`** false certifications |
| **Fixed-Budget Top-$k$ Regret** (`2,880` held-out DAGs, `240` replicates, `f = 0.20`) | **$R_j$: `0.00742 ± 0.00748`** (median `0.00497`; Spearman $\rho = 0.9833$) vs. $T_j$ `0.14829` (`20.0x`), $H_j$ `0.28885` (`38.9x`), Abbe `0.29680` (`40.0x`), Ancestry `0.55904`, LocalUp `0.91846`, $M_j$ `0.93316` |
| **Hardest Reconvergent Stratum ($w \ge 0.50$, `f = 0.20`)** | **$R_j$: `0.01942`** (median `0.01327`) vs. $T_j$ `0.41501` (`21.4x`), $H_j$ `0.85235` (`43.9x`), Abbe `0.86449` (`44.5x`) |
| **Interval-Resolved Reversals** (`2,880` held-out DAGs) | Pooled rate **`0.198%`** (`696/2,880` scenarios: `466/1,440` at $B=0.5$, `230/1,440` at $B=1.0$) |
| **Two-Stage Certified Top-$k$ Screening** (`f = 0.20`, zero MC trials) | Stage 1 **`47.5%`** -> Stage 2 **`78.9%`** (`+31.5 pp`); **`16.25%`** (`468/2,880`) 100% deterministically certified; solver-core aggregate speedup **`2.00x`** vs. full $T_j$ and **`18.65x`** vs. $10^5$-trial MC (replicate medians `2.24x` / `56.23x`) |
| **Self-Diagnosing Bracket Width Gate ($W_{\max} \ge 0.10$)** | **`100.0%` recall (`0` FN)** across both dev (`196/720 = 27.2%` cleared) and held-out (`788/2,880 = 27.4%` cleared, `33.3%` precision) |
| **CSR Scalability & Kernel Memory** | Near-linear $O(\|V\|+\|E\|)$ (`b = 1.045` sparse, `b = 1.022` dense); propagation kernel peak heap **`<= 8.27 KB`** (`1,000` nodes sparse) / **`2.37 KB`** (`250` nodes dense) |
| **1M-Trial Precision Audits (`48` runs)** | **`100.0%`** of nodes inside $h_{100k}$ Hoeffding bands; max $\|\hat{\pi}_{100k} - \hat{\pi}_{1M}\| = 0.004752$; `0` empty intersections |

### Non-Pooled Real-Domain Instantiations (Gate A / Gate B)

| Domain Case | Topology & Scenarios | Gate A (Structural) | Gate B (Outcome) | Key Mechanism Finding | Redistribution |
| --- | --- | :---: | :---: | --- | --- |
| **Urban Drainage** (DPWH CDO Bitan-ag–Kolambog) | `11N / 11E` reconvergent DAG, `67` runs | **PASS** | **FAIL** | `J_AGORA_CONF` exact $\max(R - \pi) = 0.05108$ | Restricted (`not in git`) |
| **Software Dependency** (`npm:express@4.18.2`) | `71N / 128E` DAG, `7` OSV roots, `5` $\tau$-sweep + `12` stochastic | **PASS** | **N/A** | Exact root $R(\tau=1) = 0.997528076171875$ | Public (`in git`) |
| **Electrical Distribution** (Caltech SoCal 28-Bus Comp. 2) | `12N / 11E` radial arborescence, `43` measured-$L/C$ runs | **PASS** | **FAIL** | `43/43` exact tree collapse $\max\|R - \pi\| \le 2.22 \times 10^{-16}$ | Restricted (`not in git`) |

## Contents

- [Model & Receiving-State Bracket](#model--receiving-state-bracket)
- [Python Package API](#python-package-api)
- [Data Privacy & Redistribution Boundary](#data-privacy--redistribution-boundary)
- [Repository Structure](#repository-structure)
- [Legacy Layer-1 & External Domain Workflows](#legacy-layer-1--external-domain-workflows)
- [Scope and Limitations](#scope-and-limitations)
- [Citation](#citation)

## Model & Receiving-State Bracket

GBBRPM requires a finite directed acyclic graph (DAG) and evaluates nodes in
topological order. For a directed edge $i \to j$:

$$
Q_{ij} = S_{ij}\tau_{ij}R_i = w_{ij} R_i
$$

where $R_i \in [0, 1]$ is upstream propagated risk, $S_{ij} \in [0, 1]$ is edge
susceptibility (or $S_{ij} = \min(1, L_{ij}/C_{ij})$ from primitive load $L_{ij} \ge 0$
and capacity $C_{ij} > 0$), and $\tau_{ij} \in [0, 1]$ is transmission severity.
The receiving-node update is the bounded complement-product recursion:

$$
R_j = 1 - (1-B_j)\prod_{i \in P(j)}(1-Q_{ij})
$$

Under independent Bernoulli primitives $(Z_j \sim \mathrm{Bernoulli}(B_j),\; E_{ij} \sim \mathrm{Bernoulli}(w_{ij}))$,
the exact receiving probability $\pi_j = \Pr(X_j = 1)$ satisfies the nested
receiving-state bracket:

$$
M_j \;\le\; T_j \;\le\; \pi_j \;\le\; R_j \;\le\; H_j
$$

with zero-extra-pass diagnostic width $W_j = R_j - M_j$. Operationalizing
$[M_j, R_j]$ (Stage 1, global $O(|V|+|E|)$) and targeted $[T_j, R_j]$ on the
residual uncertain band $U_k^{(1)}$ (Stage 2) yields **Two-Stage Deterministic
Certified Top-$k$ Screening** with zero Monte Carlo trials on all certified
nodes ($I_k^{(2)} \cup O_k^{(2)}$).

## Python Package API

The installable `gbbrpm` package exposes the domain-agnostic calculation engine
(`gbbrpm.__version__ == "0.1.0"`, preserved for backwards compatibility with
`gbbrpm-prototype`):

```python
from gbbrpm import derive_susceptibility, evaluate_gbbrpm
```

Nodes require `node` and `B`; edges require `source`, `target`, and **either**
an explicit `S` **or** both `L` and `C` (fail-closed validation rejects
non-finite inputs, cycles, out-of-range values, and ambiguous dual `S` + `L,C`
rows). Optional `tau` defaults to `1.0`. The benchmark CSR/screening modules
are available under `gbbrpm.csr_graph`, `gbbrpm.exact_ref`, `gbbrpm.mc_ref`,
`gbbrpm.benchmark_comparators`, `gbbrpm.certified_screening`,
`gbbrpm.benchmark_metrics`, and `gbbrpm.generators`.

## Data Privacy & Redistribution Boundary

This public repository contains **zero** restricted third-party or government
FOI raw datasets. Strictly excluded via `.gitignore` and verified absent from
`git ls-files` by automated tests (`tests/protocol_freeze_test.py`,
`tests/heldout_and_outputs_test.py`, `scripts/verify_reproduction.py`):

- `data/drainage/dpwh_cdo_bitanag_kolambog/` and `results/drainage/dpwh_private/`
  (DPWH Regional Office X `FOI-REQ-2026-7383` raw conduit tables — non-redistribution clause).
- `data_caltech*/`, `results/electrical/caltech_component2_private/`, and
  `dataset_api_credentials.json` (Caltech SoCal 28-Bus raw phasor measurements and credentials).

Only non-identifying aggregate metrics (`results/heldout_eval/domain_cases_v2_summary.json`)
and external file SHA-256 digests (`external_restricted_hashes` in
`protocol_freeze_manifest_v2.0.0.json`) are published. See
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for data access instructions.

## Repository Structure

```text
gbbrpm-experiments/
├── CITATION.cff                          # Zenodo / CFF 1.2.0 archival citation metadata
├── README.md
├── REPRODUCIBILITY.md                    # Clean-venv setup, runtimes & data boundaries
├── REPRODUCIBILITY_STATUS.md             # Historical Layer-1 & v2.0.0 verification log
├── pyproject.toml
├── requirements-lock-v2.0.0.txt          # Pinned Python 3.13 environment lockfile (frozen)
├── requirements.txt
├── gbbrpm/                               # Core engine & frozen v2.0.0 benchmark modules
│   ├── __init__.py
│   ├── core.py
│   ├── csr_graph.py
│   ├── exact_ref.py
│   ├── mc_ref.py
│   ├── benchmark_comparators.py
│   ├── certified_screening.py
│   ├── benchmark_metrics.py
│   └── generators.py
├── scripts/                              # v2.0.0 runners, paper generator & verifier
│   ├── build_protocol_freeze_manifest.py # Frozen freeze manifest builder/verifier
│   ├── run_dev_pilot.py                  # Frozen Step 4 dev compute pilot & controls
│   ├── run_heldout_eval.py               # Held-out 3,060-run benchmark runner
│   ├── run_scalability_v2.py             # Sparse/dense CSR + paired MC scalability
│   ├── run_domain_cases_v2.py            # Non-pooled 3-domain v2 evaluation
│   ├── generate_paper_outputs.py         # Dual Thesis/Elsevier v2 + legacy tables/figures
│   ├── verify_reproduction.py            # One-command freeze + manifest + privacy + pytest gate
│   └── ...                               # Legacy SWMM/software/electrical case builders
├── data/                                 # Public fixtures (reconstructed, historical, SWMM, express, socal sample)
├── results/
│   ├── protocol_freeze/                  # protocol_freeze_manifest_v2.0.0.json (immutable)
│   ├── dev_pilot/                        # Frozen Step 4 dev pilot & controls outputs
│   ├── heldout_eval/                     # Frozen Step 6 held-out CSVs & summary JSONs
│   ├── paper_v2/                         # Dual-target Thesis & Elsevier Paper 1 outputs + manifest
│   └── paper/                            # Legacy Layer-1 publication figures/tables + manifest
├── docs/                                 # Protocol freeze & domain case documentation
└── tests/                                # 88 pytest cases + standalone legacy test scripts
```

## Legacy Layer-1 & External Domain Workflows

The repository retains full backwards compatibility with the Layer-1 historical
validation suite (`N1`–`N5`, `161` controlled scenarios), the separate SWMM
external hydraulic reference workflow, the public `npm:express@4.18.2` software
case, and the SoCal 28-Bus electrical preprocessing/Component-2 adapters.

### Layer-1 Historical Validation Suite

Three historical data groups are retained (`--data-source historical` default,
or `--data-source recovered`): `data/historical/` (reconstructed historical
validation inputs reproducing N5 outlet risk near `0.70864` and ranking
`N13 > N19 > N16`), `data/recovered_candidate/`, and `data/reconstructed/`.

```bash
python run_experiments.py --data-source historical
python inspect_results.py
```

Standalone Layer-1 regression scripts:

```bash
python tests/package_api_test.py
python tests/smoke_test.py
python tests/reproducibility_test.py
python tests/generic_properties_test.py
python tests/software_case_test.py
python tests/electrical_case_test.py
python tests/paper_outputs_test.py
python tests/swmm_reference_test.py
```

### SWMM External Hydraulic Reference

```bash
python scripts/run_swmm_and_extract.py
python scripts/compare_swmm_reference.py
```

Uses the stored 12-scenario blockage suite under `data/swmm/` to compute
outside-downstream-scope hydraulic shares (~`0.7120` max depth, ~`0.4053`
flooding volume) and tie-aware top-20% overlap. SWMM is an external hydraulic
reference, not a calibration target.

### Software Dependency (`npm:express@4.18.2`) & Electrical (`SoCal 28-Bus`) Builders

```bash
# Public npm/Express 4.18.2 case (see docs/software_domain_case.md)
python scripts/build_software_case.py --dependencies-json path/to/express_dependencies.json

# Public SoCal 28-Bus topology sample (see docs/electrical_domain_case.md)
python scripts/build_electrical_case.py --topology-source path/to/sample_dataset.zip
```

Optional private Caltech Component 2 adapter scripts
(`scripts/build_caltech_component2.py`, `scripts/run_caltech_component2_experiments.py`)
and DPWH drainage builder (`scripts/build_dpwh_drainage_case.py`) operate only
on local restricted datasets held outside version control.

## Scope and Limitations

GBBRPM v1 is a lightweight, interpretable, fail-closed bounded risk-propagation
and certified screening framework for finite DAGs under independent Bernoulli
primitives. It does **not** model:

- Full hydraulic dynamics, backwater effects, surcharge/ponding feedback, or bidirectional/cyclic flows.
- Common-cause external shocks or inhibitory edge interactions beyond positive-association bounds.
- Empirical field-outcome calibration (Gate B remains FAIL for both physical infrastructure cases).

## Citation

If you use this software or benchmark suite, please cite the metadata in
[`CITATION.cff`](CITATION.cff) (CFF 1.2.0, Zenodo-ready archive metadata for
`v2.0.1` preserving immutable `v2.0.0-protocol-freeze` and
`v2.0.0-heldout-eval`).
