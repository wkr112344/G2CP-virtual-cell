# Conclusion → script → input → expected output

| Paper conclusion | Script | Input | Expected output (checksum value) |
|---|---|---|---|
| LINCS main Δ 0.2956 (95% CI 0.2918–0.2993) | `github/analysis/stability_checks/_audit_numbers.py` or as-supplied | `zenodo/source_data/frozen_prediction_matrices/frozen_perrow_three_metrics.csv` | same value as Table S1 |
| The three metrics agree in direction across matrices | same as above | same as above | Table S1 (Pearson/Spearman/cosine × drug/cell line) |
| Adaptation hyperparameters: seed 0, 24 epochs, lr 3e-4, wd 1e-4, batch 256, cosine schedule | `github/analysis/training/verify_ft_20260911.py` (L28, L118) and `github/analysis/training/p3_dcic_adapt_20260914.py` (L40, L55, L153) | the two run scripts themselves; the training caches are not redistributed | not a table: literal constants, mapped clause by clause in `github/analysis/training/README.md` |
| Training-state reversal D_beta = +0.1975, D_dcic = −0.0810, I = 0.2785 | `github/analysis/stability_checks/_patch_A_B.py` | `supplementary/frozen_multimetric_perrow_scores.csv` | Table 3, S25 |
| Crossed 2×2 CI for I, 0.2646–0.2889 (raw) and 0.1849–0.2073 (gene-mean removed) | `github/analysis/stability_checks/S21_lincs_crossed_bootstrap.py` (canonical, seed 20260930) | frozen per-row scores + `source_data/lincs_reference_matrices/*.npy` + `source_data/frozen_prediction_matrices/*.npy` | S21, Table 6, Figure 4B |
| Crossed 2×2 reversal holds 2000/2000 | `github/analysis/stability_checks/_patch_A_B.py` | same | S25 (direction_probability = 1.0) |
| Crossed CI for the main Δ, 0.2857–0.3130 | `github/analysis/stability_checks/_crossed_bootstrap_and_disease.py` | frozen per-row scores | S25 |
| Rank Spearman 0.5675 / Kendall τ 0.4110 | `github/analysis/stability_checks/_audit_numbers.py` + `_within_ref_stability.py` | per-drug ranks | S18 |
| top-10 across matrices 3/10; same-reference 7.93 / 7.04 | `_patch_A_B.py` section A (2,000 independent pairs → S17, S17c); `_within_ref_stability.py` (B = 200 → C(200,2) = 19,900 pairs → S17b) | per-row scores | S17, S17b, S17c |
| top-k vs random expectation | `github/analysis/stability_checks/_audit_numbers.py` | n_drugs = 2,037 | S22 |
| Disease shortlist boundary 0.14%–10.85%, band 11–13 | `github/analysis/stability_checks/_crossed_bootstrap_and_disease.py` | `figure_source_data/TableS_disease_perdrug_scored.csv` | `detail/S19_disease_shortlist_boundary.csv` |
| DepMap interaction 0.05632 → −0.00047 | `github/analysis/audit_and_redraw.py` (canonical generator of S6/S9; `depmap_background_control.py` uses a different bootstrap and is not used for these tables) | `zenodo/source_data/depmap_analysis_ready_*` | Table 5, S6 |
| Gene-mean baseline ≈ 0.90–0.94 | same | same | S4 |
| Positive control 0.2164 / 0.2771 / 0.1233 / 0.1621 | `github/analysis/positive_control_expression_ridge.py` (needs `X_TPM.npy`; rebuild with `github/analysis/rebuild_X_TPM.py`) | `depmap_positive_control` (+ see DATA_SOURCES for the X_TPM rebuild) | S13–S15 |
| DepMap 272-cell consistency 0.9431/0.9467 and prediction means 0.8595/0.8226 | `github/analysis/stability_checks/_recompute_depmap272.py` | `figure_source_data/DepMap_{CERES,Chronos}_272x1244.csv` + `DeepDEP_predictor_strict.csv` | S16 |
| GTEx interaction 0.07096 / 0.06187 (median of medians) | `github/analysis/07_bootstrap.py` (step `07` of the GTEx sequence `00`–`09` in the same directory) | `zenodo/source_data/gtex_reference_sensitivity` (per-sample scores) | S8, S10–S12 |
| Figures 1–7 | `python github/analysis/figure_build/build_main_figures_final.py` (Figures 2, 3, 5, 6, 7 from the shared script) and `python github/analysis/figure_build/build_figure4_lincs_gene_mean.py` (Figure 4); both resolve `zenodo/` from their own location | `zenodo/source_data`, `zenodo/supplementary` | `fig1.pdf`-`fig7.pdf` in `zenodo/figures/`; Figures 1, S1 and S2 are supplied as drawn files and are not written by either script (the scripts emit a draft panel set under `_draft_*` names) |

> Permutation control: `S28_permutation_scheme_comparison.csv` holds all three schemes — A (positional), B (within-cell-line), and C (within-cell-line restricted to strata that admit a complete drug-identity derangement; 6,800 of 6,892 records, 92 single-record strata excluded) — with observed values, null means, 95% intervals, empirical P values and record counts. `build_S28_v2.py` produced this table and audited every permutation: across 2,000 permutations per scheme no record kept its original drug and no fallback construction was needed, recorded in `S28_permutation_constraint_check.csv`. The driver is `github/analysis/supplementary_rebuild_S23_S28/build_S28_v2.py`, with `config_paths.py` and a
> `README.md` that lists the directory layout, the external inputs that are fetched rather than redistributed (the XPert SDST h5ad, the two per-pair LINCS caches, the benchmark prediction folders),
> and the commands for S27–S30. Point `GIGASCIENCE_ROOT` at a directory holding `source_data/` (the archived
> tree), `external/` and `work/`, then run the script; it re-derives the 1,343-drug set, replays the three
> schemes and rewrites `S28_permutation_scheme_comparison.csv`. Replayed on 24 Nov 2026 from the archived
> inputs: all 18 rows match the shipped table exactly (observed Pearson, null mean, both interval ends,
> empirical P, drug count, B; maximum difference 0), and scheme C again keeps 6,800 records over 1,342 drugs
> after excluding the 92 single-record groups. The shipped CSV additionally carries `n_records` and
> `n_excluded_groups` bookkeeping columns that the current script revision does not emit.

> `S31` remains the unrestricted substitution analysis; it was computed with an earlier release of the substitution pipeline, so its observed values differ from scheme A in the fourth decimal place (0.61990 versus 0.61972 for SDST/XPert) and it is labelled as a historical comparison. Table 4 reports results calculated from the original public predictions and is the main result (SDST/XPert 0.61990, beta2020/XPert 0.03249, with their original bootstrap CIs). The permutation analyses used XPert predictions regenerated with an SDPA attention fallback; observed scores and permutation null distributions from that implementation are reported separately per scheme (A/B: 0.61972 / 0.03257; C: 0.61997 / 0.03250). Table 4 uses 1,343 drugs; scheme C excludes singleton strata and evaluates 1,342 drugs over 6,800 model records, so the two are different analysis sets. The replayed point estimates are not paired with the original-prediction CIs.

> Checking convention: all key numbers use tolerance 5×10⁻⁴; interval endpoints 1×10⁻³. The one-by-one comparison
> script is `github/analysis/stability_checks/_audit_numbers.py`, driven by `EXPECTED_OUTPUTS.json`.

> **Supplementary numbering (revised 2026-12-09).** `zenodo/supplementary/` now uses the
submission-package identifiers throughout: `S1`–`S31` plus `S17b`/`S17c`, 33 files, each named exactly
as the manuscript cites it. Every file is byte-identical to its counterpart in
`04_supplementary/csv/` of the submitted package (31 matched by MD5; `S13`, `S14`, `S27` carry the
submission wording described in `zenodo/supplementary/INDEX.md`).
Analysis-stage artefacts that were not submitted — the former `S1`–`S37` drafts, duplicate tables
(`S18_coverage_ge3_rank_stability.csv`, `S22_topk_random_expectation.csv`) and the per-study detail
files — moved to `zenodo/supplementary/analysis_artifacts/` under their original names, unchanged, so
the pre-2026-12-09 numbering remains traceable. Files written before that date (for example
`PACKAGE_AUDIT_20261120.md`, `FINAL_REVIEW_FIXES_20261124.md`) still use the old identifiers; the
mapping in `zenodo/supplementary/INDEX.md` resolves them.

Figure scripts: `audit_and_redraw.py` and `reanalyse.py` are the historical generators behind Tables S6/S9 and the early panel drafts; they are kept for provenance and do not write the shipped `fig1`-`fig7` files. Run the two commands above to regenerate the figures.

### Detail files (submission `detail/`)

The submission package carries 31 numbered tables in `csv/` and 15 record-level files in `detail/`. The detail files are shipped in the snapshot under `zenodo/supplementary/detail/`, one row per file below.

| Submission file | Snapshot path |
| --- | --- |
| `detail/Supplementary Material - S17b_coverage_ge3_rank_stability.csv` | `zenodo/supplementary/detail/S17b_coverage_ge3_rank_stability.csv` |
| `detail/Supplementary Material - S17c_within_reference_spearman.csv` | `zenodo/supplementary/detail/S17c_within_reference_spearman.csv` |
| `detail/Supplementary Material - S19_context_panel_drug_ranks.csv` | `zenodo/supplementary/detail/S19_context_panel_drug_ranks.csv` |
| `detail/Supplementary Material - S19_context_panel_summary.csv` | `zenodo/supplementary/detail/S19_context_panel_summary.csv` |
| `detail/Supplementary Material - S19b_disease_shortlist_boundary.csv` | `zenodo/supplementary/detail/S19b_disease_shortlist_boundary.csv` |
| `detail/Supplementary Material - S19c_disease_direction_check.csv` | `zenodo/supplementary/detail/S19c_disease_direction_check.csv` |
| `detail/Supplementary Material - S19d_disease_inside_outside_verdict.csv` | `zenodo/supplementary/detail/S19d_disease_inside_outside_verdict.csv` |
| `detail/Supplementary Material - S23_signature_pair_audit.csv` | `zenodo/supplementary/detail/S23_signature_pair_audit.csv` |
| `detail/Supplementary Material - S23b_beta_matrix_vs_dcic_gctx.csv` | `zenodo/supplementary/detail/S23b_beta_matrix_vs_dcic_gctx.csv` |
| `detail/Supplementary Material - S23b_summary.csv` | `zenodo/supplementary/detail/S23b_summary.csv` |
| `detail/Supplementary Material - S26_matched_vs_mispaired_pearson_historical_schemeA.csv` | `zenodo/supplementary/detail/S26_matched_vs_mispaired_pearson_historical_schemeA.csv` |
| `detail/Supplementary Material - S26_per_row_pearson.csv` | `zenodo/supplementary/detail/S26_per_row_pearson.csv` |
| `detail/Supplementary Material - S26_permutation_constraint_check.csv` | `zenodo/supplementary/detail/S26_permutation_constraint_check.csv` |
| `detail/Supplementary Material - S26_permutation_scheme_comparison.csv` | `zenodo/supplementary/detail/S26_permutation_scheme_comparison.csv` |
| `detail/Supplementary Material - S26_xpert_transigen_matched_summary.csv` | `zenodo/supplementary/detail/S26_xpert_transigen_matched_summary.csv` |
