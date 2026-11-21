# Gold feature correlation and redundancy analysis

## Scope and method

This exploratory analysis covers all 117 frozen candidate features using 2,063 chronological development training rows (2016-11-07 to 2024-11-03). The saved evaluation/holdout rows were excluded. Pearson correlations use pairwise-complete values; each estimate's paired count is in `pairwise_sample_counts.csv`. Undefined correlations remain blank. Constant features and features with at least 99% modal-value share are explicitly flagged in `missingness_summary.csv`.

The alternate policy uses the saved complete-case model artifact, matched by `source_row_index`, restricted to the same training rows (1,115 observations). This preserves the model run's complete-case eligibility while preventing holdout inspection. No imputation is performed. The complete-case subset is necessarily earlier/less complete-data-rich than the full training history; differences therefore reflect both sample coverage and missingness policy.

Clustering uses average linkage on `1 - abs(r)`. Average linkage works with a general dissimilarity matrix; Ward linkage is not used because correlation-derived dissimilarities are not guaranteed Euclidean. Undefined correlations receive maximum distance 1 and remain undefined in correlation outputs. Clusters are cut at distance 0.10, corresponding to the declared |r| threshold; clusters summarize structure and do not imply interchangeability.

Feature provenance is mapped using the Gold feature builder's explicit price, risk, cross-asset, macro, COT, and interaction definitions plus the Silver and Market builder outputs. Cross-asset Gold features are grouped by the source series they depend on. Group summary values are mean absolute correlation; within-group self-pairs are excluded and contributing pair counts are in `feature_group_pair_counts.csv`.

## Findings

- 14 unique pairs meet |r| ≥ 0.90 under pairwise-complete estimates; 1 are unique to this policy and 3 unique to complete-case.
- The full Gold builder feature universe (75 features, including cross-asset, macro/COT, and interaction outputs) contributes 4/2775 possible pairs at the threshold (0.1%), compared with 14/6786 (0.2%) across all features. By pair proportion, Gold-builder features show less redundancy.
- 12 multi-feature clusters appear at the stated linkage cut. Review `cluster_summary.csv` and `feature_clusters.csv` for memberships.
- 321 feature pairs shift by at least 0.10 correlation units across policies. The largest absolute differences are listed first in `correlation_policy_comparison.csv`.
- 0 features have fewer than 30 nonmissing training observations and are flagged as insufficiently covered.
- Silver features have mean |r|=0.102 (n=1260 feature pairs) and Market features mean |r|=0.080 (n=364) against the Gold price/risk group. These are descriptive magnitudes, not direction or predictive value.

### Multi-feature cluster memberships

- Cluster 8 (2 features; 1 within-cluster threshold pairs): gold_vix_z252_lagged; market_vix_zscore_252d.
- Cluster 19 (2 features; 1 within-cluster threshold pairs): gold_silver_ratio_z252_lagged; silver_silver_gold_ratio_zscore_252d.
- Cluster 20 (2 features; 1 within-cluster threshold pairs): gold_silver_relative_momentum_20_lagged; silver_silver_relative_strength_vs_gold_20d.
- Cluster 21 (2 features; 1 within-cluster threshold pairs): gold_silver_momentum_20_lagged; silver_silver_momentum_20d.
- Cluster 25 (3 features; 3 within-cluster threshold pairs): gold_momentum_20; gold_directional_balance_20; gold_downside_variance_share_20.
- Cluster 35 (2 features; 1 within-cluster threshold pairs): silver_silver_momentum_5d; silver_silver_relative_strength_vs_gold_5d.
- Cluster 69 (2 features; 1 within-cluster threshold pairs): gold_real_yield_10y_pct; gold_fed_funds_rate_pct.
- Cluster 72 (2 features; 1 within-cluster threshold pairs): silver_silver_sp500_correlation_60d; silver_silver_sp500_beta_60d.
- Cluster 73 (2 features; 1 within-cluster threshold pairs): silver_silver_vix_correlation_60d; silver_silver_vix_beta_60d.
- Cluster 80 (2 features; 1 within-cluster threshold pairs): silver_silver_dxy_correlation_60d; silver_silver_dxy_beta_60d.
- Cluster 97 (2 features; 1 within-cluster threshold pairs): silver_silver_log_return_1d; silver_silver_return_shock_robust_z_60d.
- Cluster 102 (2 features; 1 within-cluster threshold pairs): silver_silver_gold_neutral_return_1d; silver_silver_gold_neutral_shock_robust_z_60d.

### Strongest positive correlations

- `gold_momentum_20` / `gold_directional_balance_20`: r=0.954, n=2043.
- `gold_silver_momentum_20_lagged` / `silver_silver_momentum_20d`: r=0.947, n=2042.
- `silver_silver_log_return_1d` / `silver_silver_return_shock_robust_z_60d`: r=0.943, n=2032.
- `silver_silver_vix_correlation_60d` / `silver_silver_vix_beta_60d`: r=0.937, n=1895.
- `silver_silver_gold_neutral_return_1d` / `silver_silver_gold_neutral_shock_robust_z_60d`: r=0.936, n=1987.

### Strongest negative correlations

- `gold_silver_ratio_z252_lagged` / `silver_silver_gold_ratio_zscore_252d`: r=-0.962, n=1936.
- `gold_directional_balance_20` / `gold_downside_variance_share_20`: r=-0.944, n=2048.
- `gold_silver_relative_momentum_20_lagged` / `silver_silver_relative_strength_vs_gold_20d`: r=-0.903, n=2042.
- `gold_momentum_20` / `gold_downside_variance_share_20`: r=-0.900, n=2043.
- `gold_silver_momentum_20_lagged` / `gold_silver_relative_momentum_20_lagged`: r=-0.889, n=2042.

### Highest-absolute pairs

- `gold_silver_ratio_z252_lagged` / `silver_silver_gold_ratio_zscore_252d`: r=-0.962, n=1936.
- `gold_momentum_20` / `gold_directional_balance_20`: r=0.954, n=2043.
- `gold_silver_momentum_20_lagged` / `silver_silver_momentum_20d`: r=0.947, n=2042.
- `gold_directional_balance_20` / `gold_downside_variance_share_20`: r=-0.944, n=2048.
- `silver_silver_log_return_1d` / `silver_silver_return_shock_robust_z_60d`: r=0.943, n=2032.
- `silver_silver_vix_correlation_60d` / `silver_silver_vix_beta_60d`: r=0.937, n=1895.
- `silver_silver_gold_neutral_return_1d` / `silver_silver_gold_neutral_shock_robust_z_60d`: r=0.936, n=1987.
- `silver_silver_sp500_correlation_60d` / `silver_silver_sp500_beta_60d`: r=0.928, n=1895.

### Largest missingness-sensitive differences

- `gold_return_past_q05` / `gold_cpi_level`: r_pair=-0.290, r_complete=0.084, Δr=-0.374, n_pair=1936, n_complete=1115.
- `gold_realized_volatility_60` / `gold_cpi_level`: r_pair=0.252, r_complete=-0.122, Δr=+0.374, n_pair=2015, n_complete=1115.
- `gold_return_past_q95` / `gold_cpi_level`: r_pair=0.442, r_complete=0.115, Δr=+0.328, n_pair=1936, n_complete=1115.
- `gold_cpi_level` / `silver_silver_realized_volatility_60d`: r_pair=0.285, r_complete=-0.042, Δr=+0.327, n_pair=2003, n_complete=1115.
- `gold_cot_noncomm_gross_share_of_oi` / `silver_silver_sp500_beta_60d`: r_pair=-0.114, r_complete=0.175, Δr=-0.289, n_pair=1895, n_complete=1115.
- `gold_return_past_q05` / `silver_silver_gold_correlation_120d`: r_pair=0.195, r_complete=-0.090, Δr=+0.284, n_pair=1936, n_complete=1115.
- `gold_cot_noncomm_gross_share_of_oi` / `silver_silver_sp500_correlation_60d`: r_pair=-0.156, r_complete=0.122, Δr=-0.278, n_pair=1895, n_complete=1115.
- `gold_silver_return_beta_120_lagged` / `gold_cot_net_spec_share_of_oi`: r_pair=0.285, r_complete=0.011, Δr=+0.274, n_pair=1972, n_complete=1115.

## Follow-up

Clusters with repeated transformations, overlapping lookback windows, or close variants warrant permutation-importance stability checks and predeclared ablation experiments on training/tuning data. No feature is removed here. Correlation does not establish causation, point-in-time availability, or predictive importance. The dataset contract remains exploratory and source clocks are unverified; these results are not trading evidence. Correlations may also be unstable under regime changes and small pairwise sample sizes. Pairs with fewer than 30 observations should be treated as insufficiently covered.

## Artifacts

Figures 01–07 are exported as PNG (300 DPI), SVG, and PDF. Empty correlation cells denote undefined estimates. Missingness and paired-count figures use explicit count/percentage units. All input and output fingerprints are recorded in `manifest.json`.
