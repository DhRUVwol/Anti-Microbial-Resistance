# Full Cohort (~7800 Genomes) Scaling & Final Benchmark

This plan details the full end-to-end scale-up of the mutation pipeline to the complete dataset (`data/processed/merged_df_dataset.csv`), enforcing strict leakage removal and rigorous machine learning evaluation.

## User Review Required

- **LightGBM:** Phase 7 requests LightGBM. Since this is an external dependency, I will ensure `lightgbm` is installed in the Python environment, otherwise I will install it via `pip`.
- **SHAP Analysis:** Phase 9 requests SHAP analysis if feasible. I will use the `shap` Python library to generate feature importance plots for the tree-based models and save them as PNGs.
- **Time/Compute:** Phases 2 and 3 involve downloading and processing ~7800 FASTA files. This will be an extensive background operation. I will design the scripts to be fully parallelized and resumable.

## Proposed Changes

### Phase 1: Full Genome Cohort Preparation
- Script: `src/full_cohort_prep.py`
- Read `merged_df_dataset.csv`. Extract all unique `genome_id`s, removing duplicates.
- Write `genome_ids_full.txt` and output the summary statistics (Total isolates, Resistant count, Susceptible count).

### Phase 2: Large-Scale FASTA Download
- Script: `src/download_fastas_full.py`
- Use `concurrent.futures.ThreadPoolExecutor` to download `.fna` files from BV-BRC to `data/fasta_full/`.
- Ensure robust retry mechanisms, timeout handling, and graceful skipping of already downloaded files.
- Produce `download_report_full.csv`.

### Phase 3: Large-Scale AMRFinderPlus Processing
- Script: `src/run_amrfinder_full.py`
- Use `concurrent.futures.ProcessPoolExecutor` to run `amrfinder -n <fna> -O Escherichia --plus -o <out_tsv>` across multiple CPU cores.
- Save outputs to `data/amrfinder_outputs_full/`.
- Generate `amrfinder_summary_full.csv`.

### Phase 4: Mutation Feature Generation
- Script: `src/parse_amrfinder_full.py`
- Parse all TSV files to construct a wide binary feature matrix.
- Ensure consistent `MUT_` and `GENE_` prefixes and include all discovered features.
- Output `data/processed/mutation_features_full.csv`.

### Phase 5 & 6: Build Final Aligned Dataset & Setup Split
- Script: `src/align_datasets_full.py`
- INNER JOIN `merged_df_dataset.csv` and `mutation_features_full.csv` on `genome_id`.
- Explicitly drop all post-test phenotype columns (`measurement_value`, `measurement`, `testing_standard`, etc.).
- Generate a unified Stratified Train/Test Split (fixed random seed) and persist it to `train_indices_full.csv` and `test_indices_full.csv`.
- Output `final_full_dataset.csv`.

### Phase 7 & 8: Benchmark Models & Cross Validation
- Script: `src/final_validation_pipeline_full.py`
- Load the identical test split for **Dataset A (Mutations Only)** and **Dataset B (Original + Mutations)**.
- Train XGBoost, LightGBM, Random Forest, and MLP without hyperparameter optimization.
- Perform Stratified 5-Fold Cross Validation for each model and dataset.
- Calculate and log all requested metrics (Accuracy, ROC-AUC, PR-AUC, MCC, etc.) with means and standard deviations.

### Phase 9: Feature Importance Analysis
- Script: `src/final_feature_importance_full.py`
- Train XGBoost and LightGBM on Dataset B.
- Extract and rank the Top 100 features, specifically looking for `MUT_parC_S80I`, `MUT_gyrA_D87N`, `MUT_gyrA_S83L`, `MUT_parE_S458A`, and `GENE_aac(6')-Ib-cr5`.
- Attempt to generate a SHAP summary plot if `shap` is installed.

### Phase 10: Final Scientific Report
- Document the entire pipeline, all outputs, metrics, and final verdicts in `walkthrough.md`.
- Explicitly answer all 9 user-defined scientific questions to serve as the foundation for the final manuscript.

## Verification Plan
- Logs will be heavily audited after FASTA downloads and AMRFinderPlus.
- The `align_datasets_full.py` script will print out the dropped columns to guarantee zero leakage.
- The final metric tables will visually confirm the predictive value of the mutations.
