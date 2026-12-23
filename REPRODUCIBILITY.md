# Reproducibility Guide — GBBRPM (`v2.0.0` Protocol Freeze & `v2.0.1` Hygiene)

This guide specifies the exact software/hardware environment, clean-venv setup,
one-command verification, end-to-end 5-script reproduction pipeline, expected
runtimes, deterministic parity tolerances, and public vs. restricted data
boundaries for the **Graph-Based Bounded Risk Propagation Model (GBBRPM)**
benchmark repository.

---

## 1. Protocol Freeze & Version Lineage

| Tag / Version | Commit | Scope | Protocol Freeze Status |
| --- | --- | --- | --- |
| `v2.0.0-protocol-freeze` | `0b986e4` | Immutable freeze of all `35` core code, generator, lockfile, public-fixture, and dev-control files prior to held-out evaluation (`eval_seeds_evaluated = 0`, `eval_outcomes_inspected = false`). | `35/35 PASS` (`sha256=4768993e2f1b8dc6e75745d44dd8c68a92081d78e0430800f4539c4d5521e0bc`) |
| `v2.0.0-heldout-eval` | `76ae58c` | Execution of the frozen held-out benchmark (`4,316` primary + `48` $10^6$-trial precision audits + `158` scalability rows + `115` non-pooled domain runs) and dual-target Thesis/Elsevier outputs (`results/paper_v2/`). | `35/35 PASS` (unchanged) |
| `v2.0.1` (post-freeze hygiene) | *current `main`* | Non-frozen maintenance release updating only files outside the `35`-file freeze manifest (`tests/heldout_and_outputs_test.py`, `scripts/generate_paper_outputs.py`, `README.md`, `REPRODUCIBILITY.md`, `scripts/verify_reproduction.py`, `CITATION.cff`). Zero bytes of any frozen source or result CSV/JSON are modified. | **`35/35 PASS`** (identical manifest SHA-256) |

The canonical machine-readable freeze contract is
[`results/protocol_freeze/protocol_freeze_manifest_v2.0.0.json`](results/protocol_freeze/protocol_freeze_manifest_v2.0.0.json).

---

## 2. Verified Hardware & Software Environment

### Reference Freeze Environment (`v2.0.0-protocol-freeze`)

- **OS / Architecture:** `Windows-11-10.0.26200-SP0` (`AMD64`, `12` logical CPUs; held-out parallel pool: `8` `ProcessPoolExecutor` workers)
- **Python:** `3.13.14` (`cp313-win_amd64`)
- **Pinned Lockfile:** [`requirements-lock-v2.0.0.txt`](requirements-lock-v2.0.0.txt) (`sha256=9e5f00424928a58c29d3724b3e1f0970eba9c7e1a81ad1818dc73babc0b853e3`)
- **Core Pinned Packages:**
  - `numpy==2.2.0`
  - `scipy==1.15.2`
  - `pandas==2.2.3`
  - `networkx==3.4.2`
  - `matplotlib==3.10.1`
  - `pytest==9.0.3`
  - `swmm-toolkit==0.17.0`
  - `pyarrow==25.0.1`, `openpyxl==3.1.5`, `pypdfium2==5.13.0`, `pillow==11.1.0`

### Independent Clean-Venv Replication Audit

An independent clean-venv replication (fresh Python `3.13.1` venv on
`Windows-11-10.0.26300-SP0` installed strictly from
`requirements-lock-v2.0.0.txt` in an isolated repository copy) verified:
- **9 / 9 reproduced CSV files** (`4,527` total rows, `778 / 778` scientific columns): **`max_abs_diff = 0.000e+00`** (100% exact bit-for-bit scientific parity).
- **4 / 4 summary JSON files:** `domain_cases_v2_summary.json` (`556/556` exact `0.0`), `dev_controls_summary.json` (`539/539` scientific exact `0.0`), `heldout_eval_summary.json` (`72,997` scientific leaves, max delta `1.421e-14` = 1 ULP IEEE-754 float64 rounding).
- **0** bracket violations, **0** Abbe violations, **0** false certifications across all runs.

---

## 3. Clean-Venv Setup

### Windows PowerShell 5.1

```powershell
# From the root of gbbrpm-experiments
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-lock-v2.0.0.txt
pip install --no-deps -e .
```

### Linux / macOS (`bash`)

```bash
# From the root of gbbrpm-experiments
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-lock-v2.0.0.txt
pip install --no-deps -e .
```

*(Note: `requirements-lock-v2.0.0.txt` pins `colorama==0.4.6` and pure-Python /
standard manylinux wheels; all 30 packages install cleanly on Python 3.13 across
Windows, Linux, and macOS.)*

---

## 4. One-Command Verification (Recommended First Check)

Verify freeze immutability, `paper_v2_manifest.json` integrity, privacy
compliance, and all `88` automated tests in a single command (~10–15 s):

```powershell
python scripts/verify_reproduction.py
```

Optional flags:
- `--verbose`: streams full `pytest -v` and sub-check logs.
- `--skip-pytest`: runs freeze + `paper_v2_manifest.json` + privacy checks only (~1–2 s).

### Cross-Platform CRLF/LF Checkout Note (`v2.0.1` Parity)

During `v2.0.0-heldout-eval`, seven CSV/JSON files in `results/heldout_eval/`
were written with Windows CRLF (`\r\n`) endings and hashed into
`results/paper_v2/paper_v2_manifest.json` before `.gitattributes`
(`*.csv text eol=lf`, `*.json text eol=lf`) normalized tracked text files to LF
(`\n`) in Git. To avoid mutating any frozen `v2.0.0` manifest or result file,
`tests/heldout_and_outputs_test.py` and `scripts/verify_reproduction.py` check
exact raw SHA-256 first and accept exact LF/CRLF-normalized SHA-256 on text
(`.csv`, `.json`, `.txt`, `.tex`) inputs while keeping binary outputs (`.pdf`,
`.png`) and the protocol-freeze manifest strictly raw-byte checked.

---

## 5. Full End-to-End 5-Script Benchmark Reproduction

> **Important (Non-Destructive Execution):** `scripts/run_domain_cases_v2.py`
> and `scripts/generate_paper_outputs.py` write relative to the repository
> root. To preserve the checked-out frozen baseline for side-by-side diffing,
> copy the repository to a clean scratch directory before running the full
> pipeline. Keep `results/paper/paper_outputs_manifest.json` intact prior to
> Step 2, as `gbbrpm/generators.py` verifies frozen Express input hashes
> against it.

### Execution Order & Expected Wall-Clock Runtimes

| Step | Command | Default Write Target | Measured Wall Time (8 workers / Win11 12-CPU) | Notes |
| :---: | --- | --- | ---: | --- |
| 1 | `python scripts/run_dev_pilot.py --controls-only` | `results/dev_pilot/` | **~92–97 s** | `1,304` dev scenarios (`560` branch + `720` dev uniform + `24` dev hetero) |
| 2 | `python scripts/run_heldout_eval.py --workers 8` | `results/heldout_eval/` | **~143–176 s** | `3,060` runs: `2,880` uniform + `120` hetero + `12` Express + `48` × $10^6$-trial audits |
| 3 | `python scripts/run_scalability_v2.py` | `results/heldout_eval/` | **~122–230 s** | `158` scaling rows (`sparse`, `dense`, `paired_mc_reference`); run sequentially with low CPU contention |
| 4 | `python scripts/run_domain_cases_v2.py` | `results/heldout_eval/` *(+ local private dirs if present)* | **~2–4 s** | **Requires local DPWH/Caltech files** for the 2 restricted cases; see §6 below |
| 5 | `python scripts/generate_paper_outputs.py --target all` | `results/paper_v2/` & `results/paper/` | **~32 s** | Generates `32` v2 figures, `14` v2 tables, `26` legacy figures, `8` legacy tables, and manifests. Use `--target thesis` / `--target elsevier_paper1` for v2-only. |
| **Total** | **Full 5-script end-to-end suite** | — | **~6.6 min** (`398.5 s`) | Extrapolated single-core runtime: `~26.3 min` |

### Expected Parity vs. Expected Hardware Variance

| Artifact Class | Expected Match vs. Frozen `v2.0.0-heldout-eval` |
| --- | --- |
| All `778` scientific columns across `9` CSVs (brackets, regrets, Spearman $\rho$, screening resolution, reversal counts, Hoeffding CIs) | **Exact `0.000e+00`** (deterministic `derive_scenario_seed` + `numpy_uint64_bitpacked`) |
| Summary JSON scientific metrics (`dev_controls_summary.json`, `heldout_eval_summary.json`, `domain_cases_v2_summary.json`) | **Exact `0.0` to `<= 1.421e-14` (1 ULP)** |
| `scalability_v2.csv` peak kernel heap memory (`peak_memory_kb`) | **Exact `0.0 KB` delta** (`8.265625 KB` at `1,000N` sparse; `2.3671875 KB` at `250N` dense) |
| Deterministic LaTeX tables (`5/7` per target: inventory/assertions, bracket tightness, comparator ranking, hetero/audits, domain cases; plus `8/8` legacy tables) | **100% byte-identical** |
| Timing-dependent artifacts (`*_sec`, `speedup_*`, `median_ms`, `table_v2_certified_screening.tex` speedup columns, `table_v2_scalability.tex` runtime columns, `fig_v2_certified_screening`, `fig_v2_scalability_sparse_dense`) | **Expected hardware / OS-load variance**; scientific accuracy and memory columns remain exact |

---

## 6. Public vs. Restricted Data Boundaries

### Publicly Included in Git & Archival Releases (100% Reproducible Offline)

- **Synthetic benchmark engine & generators:** All `560` matched-branch controls, `3,600` uniform DAGs (`dev` seeds `41–45`, `eval` seeds `1001–1020`), `144` heterogeneous DAGs (`dev` seed `41`, `eval` seeds `1001–1005`), `48` $10^6$-trial precision audits (`seed 1001`), and `158` scalability DAGs.
- **Public software dependency case:** `data/software/express_4.18.2/` (`71` exact package-version nodes, `128` reversed dependency edges, frozen `osv_snapshot.json`).
- **Public reconstructed, historical, SWMM, and SoCal sample fixtures:** `data/reconstructed/`, `data/historical/`, `data/recovered_candidate/`, `data/swmm/`, `data/electrical/socal28_sample/`.
- **All frozen non-restricted aggregate results & dual-target paper artifacts:** `results/protocol_freeze/`, `results/dev_pilot/`, `results/heldout_eval/` (including non-identifying aggregate `domain_cases_v2_summary.json`), `results/paper_v2/`, and `results/paper/`.

### Restricted Datasets Excluded From Git & Zenodo Archives

The following paths are permanently gitignored, verified absent (`0` files) by
`scripts/verify_reproduction.py` and `pytest`, and NEVER included in public
commits or release tarballs:

| Dataset | Restricted Local Paths | Access & Non-Redistribution Restriction | What Is Publicly Archived | How Qualified Researchers Can Obtain Source Data |
| --- | --- | --- | --- | --- |
| **Urban Drainage** (DPWH CDO Bitan-ag–Kolambog) | `data/drainage/dpwh_cdo_bitanag_kolambog/`, `results/drainage/dpwh_private/` | DPWH Regional Office X Freedom of Information release (`FOI-REQ-2026-7383`) non-redistribution clause; raw conduit geometry and field records cannot be redistributed. | External filenames, byte sizes, and SHA-256 digests (`external_restricted_hashes` in `protocol_freeze_manifest_v2.0.0.json`) + aggregate scenario metrics in `domain_cases_v2_summary.json`. | Submit an FOI request directly to the Department of Public Works and Highways (DPWH) Regional Office X (Cagayan de Oro City, Philippines) referencing the Bitan-ag / Kolambog drainage master plan / as-built conduit records. |
| **Electrical Distribution** (Caltech SoCal 28-Bus Component 2) | `data_caltech*/`, `results/electrical/caltech_component2_private/`, `dataset_api_credentials.json` | Caltech SoCal 28-Bus Digital Twin dataset access terms prohibit public redistribution of raw phasor telemetry and API credentials. | Public topology sample (`data/electrical/socal28_sample/`), external manifest SHA-256 (`external_restricted_hashes`), and non-identifying aggregate 43-scenario summary in `domain_cases_v2_summary.json`. | Request dataset access directly from the Caltech SoCal 28-Bus authors (Xie et al., ACM e-Energy 2026, DOI `10.1145/3744255.3811717`). |

> **External Replicators Without Restricted Data:** Steps 1, 2, 3, and 5
> (using the committed non-restricted `results/heldout_eval/domain_cases_v2_summary.json`)
> plus `python scripts/verify_reproduction.py` and `pytest -v` (`88/88`) run
> completely offline with zero restricted files required. Note that
> `scripts/build_protocol_freeze_manifest.py --verify` automatically verifies
> all `35/35` tracked public files and skips external restricted hash checks
> when those restricted local files are absent on disk.
