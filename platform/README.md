# platform/ — G2CP modelling framework

This directory holds the G2CP virtual-cell platform: the reimplementation and extension of
UniPert-G2CP described in the preprint *"Cancer cell line heterogeneity imposes a primary
bottleneck for virtual perturbation screening at scale"* (manuscript ref. [26]).

**It is not the reproducibility package of the GigaScience evaluation-matrix study.**
That package is the rest of the repository — start at [`../REPRODUCTION_MAP.md`](../REPRODUCTION_MAP.md).
Nothing in this directory is needed to reproduce the paper's numbers.

## What is here

| Path | Contents |
|---|---|
| `train_*.py`, `finetune_*.py`, `pre_train_depmap.py`, `retrain_all.py` | training pipelines |
| `eval_*.py`, `smoke_b.py`, `check_map7.py` | evaluation scripts (held-out, SMD, CPI enrichment, directional accuracy, …) |
| `parse_*.py`, `fetch_real_data.py`, `download_level5.py`, `chembl_parse.py`, `merge_extra.py`, `prep_fusion.py` | data acquisition and parsing |
| `serve_g2cp.py`, `desktop_app.py`, `predict.py` | prediction API, desktop UI, single-perturbation inference |
| `*.html`, `*.docx`, `build_docs.js` | platform reports, preprint builds, manual |
| `unipret/` | model package (encoders, decoders, gene/cell modules) |
| `data/` | demo dataset and LINCS metadata used by the API and the web frontend |
| `provenance/` | split provenance, leakage audit, weight provenance records |
| `_legacy/` | historical `patch_*.py` scripts and one-off utilities, kept for traceability only |

## Running

Platform scripts expect `platform/` as the working directory, because they read `data/` beside
them:

```bash
cd platform
python serve_g2cp.py --port 8766
```

Requirements: Python 3.12+, PyTorch 2.x with CUDA, and the packages in `requirements.txt`.
See the top-level README for the full quick start and example API calls.

## Note on `_legacy/`

The `patch_*.py` scripts were written against an earlier layout and are not guaranteed to run
unchanged; they are kept because they document how specific numbers were corrected at the time.
The same applies to `_eval_*.py`, `_renumber_refs.py` and `_sync_builddocs_refs.py`.
