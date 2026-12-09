# zenodo/supplementary 编号索引（2026-12-09 起）

顶层 33 个 CSV 的文件名与投稿包一致，可直接与论文正文的 S1–S31 对号。
本文件之外的分析产物（旧编号 S1–S37、含重复项与断号）已归入 `analysis_artifacts/`，
并在 `analysis_artifacts/` 内保留原有文件名，用于追溯 2026-12-09 之前的历史。

| 论文编号 | 本目录文件名 | 2026-12-09 之前的文件名 | 备注 |
|---|---|---|---|
| S1 | `S1_weighting_and_metrics.csv` | `S1_weighting_and_metrics.csv` | 不变 |
| S2 | `S2_leave_one_cell_out.csv` | `S2_leave_one_cell_out.csv` | 不变 |
| S3 | `S3_topk_performance_ranking.csv` | `S3_topk_performance_ranking.csv` | 旧目录另有同内容 S22_topk_random_expectation.csv，已归入 analysis_artifacts/ |
| S4 | `S4_depmap_train_gene_mean_baseline.csv` | `S4_depmap_train_gene_mean_baseline.csv` | 不变 |
| S5 | `S5_depmap_raw_residualized_2x2.csv` | `S5_depmap_raw_residualized_2x2.csv` | 不变 |
| S6 | `S6_depmap_interaction_bootstrap.csv` | `S6_depmap_interaction_bootstrap_summary.csv` | 仅描述词缩短 |
| S7 | `S7_deepdep_common_grid.csv` | `S7_deepdep_common_grid_summary.csv` | 仅描述词缩短 |
| S8 | `S8_gtex_reference_product_2x2.csv` | `S8_gtex_reference_product_2x2.csv` | 不变 |
| S9 | `S9_depmap_crossed_bootstrap.csv` | `S9_depmap_crossed_bootstrap.csv` | 不变 |
| S10 | `S10_gtex_donor_medians.csv` | `S10_gtex_donor_medians.csv` | 不变 |
| S11 | `S11_gtex_donor_bootstrap.csv` | `S11_gtex_donor_bootstrap.csv` | 不变 |
| S12 | `S12_gtex_tissue_sensitivity.csv` | `S12_gtex_tissue_sensitivity.csv` | 不变 |
| S13 | `S13_depmap_positive_control_metrics.csv` | `S13_depmap_positive_control_model_metrics.csv` | 不适用值统一记为 NA（投稿规范化）；旧版见 `analysis_artifacts/S13_depmap_positive_control_model_metrics.analysis_stage.csv` |
| S14 | `S14_depmap_positive_control_genewise.csv` | `S14_depmap_positive_control_genewise_across_cell.csv` | 比旧版多 gene_symbol、entrez_id 两列；旧版见 `analysis_artifacts/…genewise_across_cell.analysis_stage.csv` |
| S15 | `S15_depmap_positive_control_interaction.csv` | `S15_depmap_positive_control_interaction_bootstrap.csv` | 仅描述词缩短 |
| S16 | `S16_depmap_272cell_consistency.csv` | `S16_depmap_272cell_consistency_and_prediction_means.csv` | 仅描述词缩短 |
| S17 | `S17_within_reference_rank_stability.csv` | `S17_within_reference_rank_stability.csv` | 不变 |
| S17b | `S17b_coverage_ge3_rank_stability.csv` | `S17b_coverage_ge3_rank_stability.csv` | 旧目录另有同内容 S18_coverage_ge3_rank_stability.csv，已归入 analysis_artifacts/ |
| S17c | `S17c_within_reference_spearman.csv` | `S17c_within_reference_spearman.csv` | 不变 |
| S18 | `S18_rank_concordance_summary.csv` | `S21_rank_concordance_summary.csv` | 编号由 S21 改为 S18（按论文正文） |
| S19 | `S19_disease_within_reference_stability.csv` | `S25_disease_within_reference_stability.csv` | 编号由 S25 改为 S19（按论文正文） |
| S20 | `S20_lincs_perdrug_raw_vs_residualized.csv` | `S24_lincs_perdrug_raw_vs_residualized.csv` | 编号由 S24 改为 S20（按论文正文） |
| S21 | `S21_lincs_crossed_bootstrap.csv` | `S23_lincs_crossed_bootstrap.csv` | 编号由 S23 改为 S21；raw 交互 0.278456（95% CI 0.264558–0.288877）的出处 |
| S22 | `S22_disease_signature_gene_counts.csv` | `S27_disease_signature_gene_counts.csv` | 编号由 S27 改为 S22（按论文正文） |
| S23 | `S23_signature_pair_summary.csv` | `S26_signature_pair_summary.csv` | 编号由 S26 改为 S23（按论文正文） |
| S24 | `S24_paired_advantage_bootstrap.csv` | `S29_paired_advantage_bootstrap.csv` | 编号由 S29 改为 S24（按论文正文） |
| S25 | `S25_sdst_beta2020_condition_audit.csv` | `S27_sdst_beta2020_condition_audit.csv` | 编号由 S27 改为 S25（按论文正文） |
| S26 | `S26_unrestricted_substitution.csv` | `S31_unrestricted_substitution.csv` | 编号由 S31 改为 S26（按论文正文） |
| S27 | `S27_matrix_swap_reporting_survey.csv` | `S33_matrix_swap_reporting_survey.csv` | 编号由 S33 改为 S27；列名与取值按“未报告”修订；旧版见 `analysis_artifacts/S33_matrix_swap_reporting_survey.analysis_stage.csv` |
| S28 | `S28_deepdep_top10_overlap.csv` | `S34_deepdep_top10_overlap.csv` | 编号由 S34 改为 S28（按论文正文） |
| S29 | `S29_depmap_controlled_within_gene.csv` | `S35_depmap_controlled_within_gene.csv` | 编号由 S35 改为 S29（按论文正文） |
| S30 | `S30_lincs_adaptation_overlap_strata.csv` | `S36_lincs_adaptation_overlap_strata.csv` | 编号由 S36 改为 S30（按论文正文） |
| S31 | `S31_seven_model_per_record_scores.csv` | `S37_seven_model_per_record_scores.csv` | 编号由 S37 改为 S31（按论文正文） |

明细表（detail/）15 个文件与投稿包 `04_supplementary/detail/` 同名同内容。

分析脚本 `github/analysis/supplementary_rebuild_S23_S28/` 的目录名与部分脚本名沿用分析阶段编号，
仅脚本文件名如此，其输出文件已按上述论文编号命名；脚本 docstring 内已注明对应关系。
