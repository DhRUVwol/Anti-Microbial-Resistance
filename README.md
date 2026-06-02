# AMR Prediction Pipeline

This repository contains a modular Python project for predicting Antimicrobial Resistance (AMR) using data from the BV-BRC and PubChem. It was migrated from a Jupyter Notebook into a robust, structured codebase suitable for production workflows.

## Directory Structure

- `data/raw/`: Contains the raw CSV datasets (`BVBRC_genome_amr.csv`, `BVBRC_sp_gene.csv`, `pubchem_antibiotics_dataset.csv`).
- `data/processed/`: Contains the final merged and processed dataframe ready for modeling.
- `src/`: Core Python modules for data processing, modeling, and evaluation.
- `main.py`: The orchestrator script that runs the entire pipeline end-to-end.
- `requirements.txt`: Python package dependencies.

## Setup Instructions

1. Ensure you have Python installed (Python 3.8+ recommended).
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Make sure the 3 raw dataset CSV files are placed in the `data/raw/` directory:
   - `BVBRC_genome_amr.csv`
   - `BVBRC_sp_gene.csv`
   - `pubchem_antibiotics_dataset.csv`

## Running the Pipeline

Execute the orchestrator script to run the pipeline sequentially:
```bash
python main.py
```

This script will:
1. Load, clean, format, merge, and filter the raw datasets.
2. Save the final merged dataset to `data/processed/merged_data.csv`.
3. Train four different models (Random Forest, XGBoost, SVM, and a TensorFlow Neural Network) on the processed features.
4. Evaluate and print the metrics (Accuracy, Classification Report) for each model.
5. Generate and save a confusion matrix heatmap for the Random Forest model.
