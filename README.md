# G2CP — A 162-Cell-Line Genome-Wide Virtual Cell Platform

Independent reimplementation and large-scale extension of **UniPert-G2CP** (Li et al., *Cell*, 2026), a unified framework for predicting transcriptomic responses to genetic and chemical perturbations.

[![Preprint](https://img.shields.io/badge/openRxiv-preprint-blue)](https://doi.org/10.64898/2026.08.10.743942)
[![License: CC0 1.0](https://img.shields.io/badge/License-CC0%201.0-lightgrey.svg)](https://creativecommons.org/publicdomain/zero/1.0/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-green.svg)](https://www.python.org/)

> **This repository hosts two things.** The G2CP platform described below is the modelling framework
> (manuscript ref. [26]). It also carries the **reproducibility package of the GigaScience paper**
> *"Evaluation matrices reverse model rankings and expose gene-mean effects in omics benchmarks"*
> (ref. [25]). **Reviewers of that paper should start at [`REPRODUCTION_MAP.md`](REPRODUCTION_MAP.md)**,
> then `zenodo/supplementary/INDEX.md` (table numbering) and `github/analysis/` (code). The platform
> sections further down are background, not the reproducibility package.

## Pinned submission snapshot

The data and code state used for the submitted manuscript is the snapshot tagged
**`gigascience-submission-20261209`** (commit at which the supplementary tables were aligned to
the manuscript's identifiers). Check out the tag, or the commit it points at:

```bash
git clone https://github.com/wkr112344/G2CP-virtual-cell.git
cd G2CP-virtual-cell
git checkout gigascience-submission-20261209   # or the commit this tag points at
```

`CITATION.cff` and the manuscript's Data Availability statement carry the commit hash.

Two earlier snapshots are kept for traceability: `a8d6b77` (tag `gigascience-submission-20261202`,
2026-12-02) and `8e22ed3` (the first reproducibility release). The 2026-12-09 commits
(`958baf6`, `87bb726`, `8e7a3de`) go beyond documentation: they renumber
`zenodo/supplementary/` to the manuscript's own identifiers (S1–S31 plus S17b/S17c), pin line
endings so the checksum lists verify on any platform, and fix the manuscript path in `run_all.sh`.
Details: [`zenodo/supplementary/INDEX.md`](zenodo/supplementary/INDEX.md).

## Overview

This repository provides:

- **162 cell lines × 32,039 compounds** — 4× compounds and 32× cell lines vs. the original paper (5 lines, 7,860 compounds)
- **12,328 genome-wide gene output** vs. original landmark genes
- **Deployed interactive API** for real-time perturbation prediction
- **Full evaluation suite** with held-out, self-consistency, and benchmark-consistent metrics
- **Qualitative case demonstrations** on literature-supported pairs: dexamethasone→TSC22D3/NFKBIA/FKBP5 (recapitulated), bortezomib→BAG3/DNAJB1/HSPA1A (recapitulated), CD36→PPARG/CEBPA (absent), metformin→SLC7A5 (partially recapitulated)

### Key Metrics

| Quantity | Value |
|---|---|
| Cell lines | 162 |
| Compounds | 32,039 |
| Genome-wide gene output | 12,328 |

Performance metrics (genetic/novel-drug PCC, directional accuracy, CPI enrichment, mechanism-clustering SMD) are reported in the [manuscript](platform/biorxiv_submission.html) together with their aggregation conventions, release-controlled evaluation sets, and confidence intervals — they are convention- and release-dependent and should not be read as single face-value numbers.

## Quick Start

### Requirements

- Python 3.12+, PyTorch 2.x with CUDA
- NVIDIA GPU ≥ 4 GB VRAM (RTX 3050 Ti tested)
- ESM-2 (8M) for protein embedding anchoring

### Installation

```bash
pip install torch numpy scipy scikit-learn rdkit-python fair-esm flask anndata
```

### Running the Prediction API

```bash
python platform/serve_g2cp.py --port 8766
```

API endpoints:

- `POST /predict` — Predict drug effect (by name or SMILES)
- `POST /gene` — Predict gene knockout effect
- `GET /health` — Service status
- `GET /cells` — List supported cell lines
- `GET /genes` — List supported genes
- `GET /drugs` — List supported drugs

### Example

```python
import requests

# Predict metformin effect on HEPG2
r = requests.post("http://127.0.0.1:8766/predict", json={
    "drug": "metformin",
    "cell_name": "HEPG2"
})
data = r.json()
print("Top upregulated genes:", [(g['g'], g['v']) for g in data['up'][:5]])
print("Top downregulated genes:", [(g['g'], g['v']) for g in data['down'][:5]])

# Predict CD36 knockout in ASC cells
r = requests.post("http://127.0.0.1:8766/gene", json={
    "gene": "CD36",
    "cell_name": "ASC"
})
data = r.json()
```

## Repository Structure

The top level is the reproducibility package; the platform lives under `platform/`.

```
.
├── README.md  CITATION.cff  LICENSE*           # what this is, how to cite, licences
├── REPRODUCTION_MAP.md                         # each paper conclusion -> script + expected output
├── DATA_SOURCES.md                             # where every input comes from, how to rebuild it
├── MANIFEST.csv  EXPECTED_OUTPUTS.json         # file inventory / expected audit values
├── run_all.sh  requirements_freeze.txt         # reproduction driver / pinned environment
├── AI_USE_RECORD.md                            # AI-use statement
├── docs/                                       # frozen review and packaging records
├── github/
│   └── analysis/                               # 76 analysis scripts, grouped by chain
├── zenodo/
│   ├── source_data/                            # 814 MB derived data (frozen predictions, matrices, panels)
│   ├── supplementary/                          # S1-S31 (+S17b/S17c), detail/, INDEX.md, analysis_artifacts/
│   ├── figures/                                # fig1-7 and Figure S1/S2
│   ├── manuscript/                             # Chinese versions of the main text and cover letter
│   ├── _svgout/                                # figure sources
│   └── checksums/                              # MD5 and SHA-256 lists
├── reproduction_outputs/                       # earlier figure set and analysis_summary.json
└── platform/                                   # G2CP platform (the modelling framework, ref. 26)
    ├── train_*.py  finetune_*.py  pre_train_*.py
    ├── eval_*.py  smoke_b.py  check_map7.py
    ├── parse_*.py  fetch_real_data.py  download_level5.py  chembl_parse.py  merge_extra.py
    ├── serve_g2cp.py  desktop_app.py  predict.py
    ├── *.html  *.docx  build_docs.js           # platform reports and preprint builds
    ├── unipret/  data/  provenance/            # model package, demo data, training provenance
    └── _legacy/                                # historical patch and one-off scripts
```

Platform scripts assume `platform/` as the working directory (they read `data/` beside them):

```bash
cd platform
python serve_g2cp.py --port 8766
```

## Data Availability

Training data sources (public):
- LINCS L1000: GSE92742 (level 5, moderated Z-scores)
- DepMap CRISPR: 23Q2 release, CERES scores
- ChEMBL 37 (CPI annotations)
- GEO: GSE61302, GSE11917, GSE17579, GSE20986, GSE21413, GSE25941, GSE33622, GSE50378, GSE50397, GSE53751, GSE62914, GSE22886, GSE60235 (13 series)

**This repository is the archival copy for the manuscript**: the snapshot tagged
`gigascience-submission-20261209`, which pins scripts, frozen prediction matrices,
aligned reference matrices, figures and supplementary tables. No trained checkpoints are
deposited: scoring is re-derived from the frozen predictions, which is what the reported
contrasts need. The tag is the identifier to check out; the manuscript cites the commit it points at.
Supplementary tables are named exactly as the manuscript cites them (S1–S31 plus S17b/S17c);
the analysis-era numbering is preserved under `zenodo/supplementary/analysis_artifacts/` and
mapped in `zenodo/supplementary/INDEX.md`. The earlier archive at 10.5281/zenodo.22720615
covers the preceding study, not this one.

The original study's open resources: [GitHub](https://github.com/lynn-1998/UniPert-G2CP_reproduce) | [Zenodo](https://zenodo.org/records/20355906)

## Citation

```bibtex
@article{wei2026g2cp,
  title={Cancer cell line heterogeneity imposes a primary bottleneck for virtual perturbation screening at scale},
  author={Wei, Kairui and Zhan, Lijing and Qi, Canyang},
  journal={bioRxiv},
  year={2026},
  doi={10.64898/2026.08.10.743942}
}

@misc{wei2026evaluationmatrices,
  title={Evaluation matrices reverse model rankings and expose gene-mean effects in omics benchmarks},
  author={Wei, Kairui and Wang, Yayu and Ren, Jiayi and Zhan, Lijing and Qi, Canyang and Li, Shuyi and Aishan, Muladili and Bi, Xuehua},
  year={2026},
  howpublished={Reproduction snapshot, tag gigascience-submission-20261209},
  note={The first entry is the related preprint; this one is the study the snapshot supports}
}
```

## License

Code in this repository is licensed under the MIT License; author-created data, model weights and figures are dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Third-party resources keep their original licences.

## Author

**Kairui Wei** — College of Medical Engineering and Technology, Xinjiang Medical University, Urumqi 830017, China

---

## Reproducibility package (GigaScience manuscript)

The complete reproducibility bundle for the evaluation-matrix study ships inside this
repository, alongside the G2CP source tree:

- `REPRODUCTION_MAP.md` — each paper conclusion mapped to the script, input, and expected output
- `MANIFEST.csv` — 404 entries: 354 files shipped to GitHub (113) or Zenodo (241), plus 50 recorded as duplicates of an archived copy (47) or as deliberately not included (3), each with its origin and role
- `github/analysis/` — analysis and figure-build scripts, including `stability_checks/_audit_numbers.py`
- `zenodo/source_data/` — frozen prediction matrices (11,275 × 978), reference matrices, and index files
- `zenodo/supplementary/` — the numbered supplementary tables under the manuscript's own identifiers: S1–S31 plus S17b/S17c at the top level, 15 detail files, and `INDEX.md` mapping each identifier to its filename. Analysis-era tables that were not submitted are kept unchanged under `zenodo/supplementary/analysis_artifacts/`
- `run_all.sh` — reproduction driver; `requirements_freeze.txt` pins the archived Python 3.11 environment

To reproduce: run `./run_all.sh` from a fresh checkout. It rebuilds S5/S6/S9 from the archived per-cell scores, checks all key numbers against `EXPECTED_OUTPUTS.json`, and optionally rebuilds the raw DepMap tables with `--data <pkg-root>` (raw pkg1–4 matrices are large and rebuilt from public sources; see `DATA_SOURCES.md`). The checker resolves all paths relative to the script and accepts `--expected`, `--data`, and `--manuscript`.

Checking convention: key numbers tolerate 5×10⁻⁴, interval endpoints 1×10⁻³. Compare one by one with
`github/analysis/stability_checks/_audit_numbers.py`, driven by `EXPECTED_OUTPUTS.json`. A verification run reported 74 checks, 0 mismatched.

## Paths

Nothing in this snapshot points at a particular machine. Scripts that read files from the
snapshot resolve the repository root from their own location. Scripts that need data kept
outside the snapshot read it from environment variables and stop with a message if a
variable is unset:

| Variable | What it should point at |
|---|---|
| `GIGASCIENCE_V5` | the LINCS working copy that holds the cache files and raw matrices |
| `GIGASCIENCE_55POINT` | the earlier submission folder used for the per-drug detail tables |
| `GIGASCIENCE_FIGWORK` | the figure working copy with `source_data/frozen_multimetric_perrow_scores.csv` |
| `GCP_WORKSPACE` | the earlier G2CP working copy with the caches |
| `GCP_SCRATCH` | any folder holding the intermediate `.npz`/`.json` files |
| `DESKTOP_ROOT` | the folder that holds the third-party inputs (GTEx tables, DepMap exports) |
