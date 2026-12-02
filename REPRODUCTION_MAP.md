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

> Supplementary renumbering in the submitted package. This snapshot keeps the original file names used during
> analysis; the submission package removes duplicated tables and closes the numbering gaps. The mapping was
> verified on 24 Nov 2026 by matching file contents (numeric columns rounded to six decimals, row count and
> header set) rather than by filename, so each package identifier below points at the file that produced it.
> Identifiers not listed are unchanged between snapshot and package.

| Package S | Snapshot file in `zenodo/supplementary/` |
|---|---|
| S1 | `S1_weighting_and_metrics.csv` |
| S2 | `S2_leave_one_cell_out.csv` |
| S3 | `S3_topk_performance_ranking.csv` (identical content to `S22_topk_random_expectation.csv`; the duplicate is dropped) |
| S4 | `S4_depmap_train_gene_mean_baseline.csv` |
| S5 | `S5_depmap_raw_residualized_2x2.csv` |
| S6 | `S6_depmap_interaction_bootstrap_summary.csv` |
| S7 | `S7_deepdep_common_grid_summary.csv` |
| S8 | `S8_gtex_reference_product_2x2.csv` |
| S9 | `S9_depmap_crossed_bootstrap.csv` |
| S10 | `S10_gtex_donor_medians.csv` |
| S11 | `S11_gtex_donor_bootstrap.csv` |
| S12 | `S12_gtex_tissue_sensitivity.csv` |
| S13 | `S13_depmap_positive_control_model_metrics.csv` |
| S14 | `S14_depmap_positive_control_genewise_across_cell.csv` |
| S15 | `S15_depmap_positive_control_interaction_bootstrap.csv` |
| S16 | `S16_depmap_272cell_consistency_and_prediction_means.csv` |
| S17 | `S17_within_reference_rank_stability.csv` — prediction-accuracy shortlist stability on the full 2,037-drug set, from 2,000 independent bootstrap pairs (mean and percentile bounds match `_patch_A_B.py` section A to Monte Carlo precision; that driver is seeded 20260930, so overlap means can differ by ≤0.25 counts while every percentile bound is identical) |
| S17b | `S17b_coverage_ge3_rank_stability.csv` — the same quantities for the 1,303 drugs with ≥3 evaluation records, from a *different* pairing scheme: 200 bootstrap rankings per matrix (`_within_ref_stability.py`, `B = 200`, V2 branch), scored over all C(200,2) = 19,900 unordered ranking pairs. Reproduced exactly (0 diff) from the shipped per-pair detail `zenodo/source_data/lincs_index/within_reference_topk_stability_replicates.csv` (`scenario = V2_ge3_cells`, `reference = beta`). Identical content to `S18_coverage_ge3_rank_stability.csv`; the duplicate is dropped |
| S17c | `S17c_within_reference_spearman.csv` — 2,000 independent within-matrix Spearman values (0.8580 beta2020, 0.8246 dcic2021) |
| S18 | `S21_rank_concordance_summary.csv` — cross-matrix rank concordance (Spearman 0.5675, Kendall τ 0.4110) |
| S19 | `S25_disease_within_reference_stability.csv` — disease-reversal rankings, 2,000 replicates with 11,175 non-independent pairs taken from the first 150 |
| S20 | `S24_lincs_perdrug_raw_vs_residualized.csv` |
| S21 | `S23_lincs_crossed_bootstrap.csv` — crossed drug × cell bootstrap, raw and gene-mean-removed. Canonical generator: `github/analysis/stability_checks/S21_lincs_crossed_bootstrap.py` (seed 20260930, 2,000 rounds); all 20 rows reproduce to float64 round-off (max absolute difference 9×10⁻¹⁷), including the raw interaction 0.278456 (95% CI 0.264558–0.288877) reported as 0.2785 (0.2646–0.2889). Do **not** use `_patch_A_B.py` section B for this table: same estimator, different RNG consumption order, returns 0.2657–0.2887 |
| S22 | `S27_disease_signature_gene_counts.csv` |
| S23 | `S26_signature_pair_summary.csv` |
| S24 | `S29_paired_advantage_bootstrap.csv` |
| S25 | `S27_sdst_beta2020_condition_audit.csv` |
| S26 | `S31_unrestricted_substitution.csv` |
| S27 | `S33_matrix_swap_reporting_survey.csv` |
| S28 | `S34_deepdep_top10_overlap.csv` |
| S29 | `S35_depmap_controlled_within_gene.csv` |
| S30 | `S36_lincs_adaptation_overlap_strata.csv` — per-drug Pearson correlations of the fixed beta-trained predictions against beta2020 and dcic2021, stratified by membership of the adaptation-training drug vocabulary (1,845 drugs) and of the adaptation holdout (192 drugs; 55 of them without an identical ECFP4 fingerprint in training). Rebuilt by `github/analysis/supplementary_rebuild_S23_S28/build_S36_adaptation_strata.py` from the archived per-drug table and the holdout recipe; the script reproduces the shipped table byte for byte (mean difference 0.2956 overall, 0.2968 training side, 0.2842 holdout, 0.3150 fingerprint-clean) |

> Detail files in the package follow the same mapping: package `detail/S17b_*` = snapshot `S17b_coverage_ge3_rank_stability.csv`
> (same content as `S18_coverage_ge3_rank_stability.csv`; B = 200 rankings → 19,900 pairs, not the 2,000-independent-pair
> scheme used by S17/S17c); `detail/S17c_*` = snapshot `S17c_within_reference_spearman.csv`;
> `detail/S18_*` = snapshot `S19_disease_shortlist_boundary.csv`;
> `detail/S19_context_panel_*` are generated in-package and have no snapshot predecessor;
> `detail/S21_*` = snapshot `S25_direction_check.csv` and `S25_inside_outside_verdict.csv`;
> `detail/S23_*` and `detail/S23b_*` = snapshot `S26_signature_pair_audit.csv`, `S26b_*.csv`;
> `detail/S26_*` = snapshot `S28_matched_vs_mispaired_pearson_historical_schemeA.csv`,
> `S28_per_row_pearson.csv`, `S28_permutation_scheme_comparison.csv`,
> `S28_permutation_constraint_check.csv`, `S28_xpert_transigen_matched_summary.csv`.
| S31 | `S37_seven_model_per_record_scores.csv` — per-record Pearson correlations of each of the seven additional models against beta2020 and dcic2021 on the records shared with the aligned matrices (Full condition, split 131419), one row per record and 686 drugs per model. The model-level summary derived from it is `source_data/B_sevenmodel.csv` |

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
