# FASTA Validation Study - Detailed Summary

This document provides a detailed end-to-end breakdown of the bioinformatics pipeline used to extract high-value biological features (mutations) from raw DNA sequences and mathematically validate their predictive power.

## 1. The Core Problem
The existing dataset contained ~623 features, likely comprising generic gene presence/absence metrics or drug descriptors. However, for fluoroquinolones (like ciprofloxacin), the primary mechanism of resistance in *E. coli* is often not about acquiring a whole new gene—it's about **point mutations** in the bacteria's existing housekeeping genes, specifically in the Quinolone Resistance-Determining Regions (QRDRs) of the *gyrA* and *parC* genes. 

Point mutations cannot be identified in a generic "gene presence" table; they must be extracted directly from the raw DNA sequence (the FASTA files).

## 2. Setting Up AMRFinderPlus
Instead of writing a custom alignment tool from scratch, we installed **NCBI AMRFinderPlus** via Conda. AMRFinderPlus is a gold-standard bioinformatics tool built by the NIH. It takes a raw FASTA sequence, translates it into proteins, and aligns it against a highly curated database of known antimicrobial resistance genes and point mutations.

## 3. Running the Orchestrator (`src/run_amrfinder.py`)
A Python script was written to iterate through the 20 randomly selected FASTA files and run them through AMRFinderPlus via the command line.

*   **The Bug:** Initially, the pipeline crashed. When running AMRFinderPlus on *E. coli* with the `--plus` flag, it automatically tries to run a virulence-factor checker called `stxtyper` (which looks for Shiga toxins). `stxtyper` failed due to a macOS/Conda architecture issue.
*   **The Fix:** Since virulence factors or Shiga toxins are irrelevant for this specific task (the focus is solely on ciprofloxacin resistance), the `--plus` flag was removed. This instructed AMRFinderPlus to *only* search the core Antimicrobial Resistance database. The pipeline immediately stabilized and successfully generated 20 `.tsv` (tab-separated) report files.

## 4. Parsing the Outputs (`src/parse_amrfinder.py`)
The TSV files from AMRFinderPlus contain dozens of columns of raw alignment data. A custom parser was written to extract exactly what was needed and convert it into machine-learning-ready features:

1.  **Filtering:** The parser scanned the TSVs specifically for rows where the `Subtype` was `POINT` (a point mutation) or where the `Class` was `QUINOLONE`.
2.  **Standardizing:** Point mutations were dynamically prefixed with `MUT_` (e.g., `MUT_gyrA_S83L`) and acquired genes with `GENE_` (e.g., `GENE_qnrS1`). This ensures clean data segregation when merged into the main neural network.
3.  **Pivoting:** The data was converted into a sparse binary matrix (`mutation_features.csv`). The rows represent the 20 `genome_ids`, the columns represent the 26 unique mutations/genes found across the group, and the values are `1` (mutation present) or `0` (mutation absent).

## 5. Statistical Validation (`src/statistical_validation.py`)
Finally, statistical validation was performed to prove that these extracted features contain strong predictive signals for ciprofloxacin resistance.

1.  The newly created `mutation_features.csv` was merged with the existing `merged_df_dataset.csv` to map the ground-truth `label` (Resistant = 1, Susceptible = 0) to each genome.
2.  The script calculated the exact frequency of every mutation in the Resistant group versus the Susceptible group.
3.  It ran a **Fisher's Exact Test** on every single mutation. This statistical test is ideal for small sample sizes to determine if there are non-random associations between two categorical variables (e.g., *Does having mutation X correlate significantly with being Resistant?*).

## The Result
The Fisher's Exact Test returned a p-value of **0.000013** for `MUT_gyrA_S83L`. 

This occurred because 7 out of 7 (100%) of the resistant isolates possessed this exact DNA substitution, while 0 out of 13 (0%) of the susceptible isolates possessed it. 

By extracting these exact point mutations directly from the FASTA files, the pipeline successfully isolated an almost perfect biological signal that the existing multilayer perceptron (MLP) was entirely missing.
