import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

def calculate_resistance_score(df, stats_dict):
    """
    Calculate a Resistance Prior Score based on statistical weights.
    Weight = Difference * -log10(p_value)
    """
    score = np.zeros(len(df))
    for gene, stats in stats_dict.items():
        if gene in df.columns:
            diff = stats.get('Difference', 0)
            p_val = stats.get('p_value', 1.0)
            # Cap p-value to avoid log10(0)
            p_val = max(p_val, 1e-300)
            weight = diff * -np.log10(p_val)
            score += df[gene] * weight
    return score

def load_datasets(data_dir="data/raw"):
    amr_df = pd.read_csv(os.path.join(data_dir, "BVBRC_genome_amr.csv"), low_memory=False)
    gene_df = pd.read_csv(os.path.join(data_dir, "BVBRC_sp_gene.csv"), low_memory=False)
    pubchem_df = pd.read_csv(os.path.join(data_dir, "pubchem_antibiotics_dataset.csv"), low_memory=False)
    return amr_df, gene_df, pubchem_df

def clean_columns(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    return df

def process_data(amr_df, gene_df, pubchem_df):
    # Clean columns
    amr_df = clean_columns(amr_df)
    gene_df = clean_columns(gene_df)
    pubchem_df = clean_columns(pubchem_df)

    # Standardize Strings
    if 'antibiotic' in amr_df.columns:
        amr_df['antibiotic'] = amr_df['antibiotic'].astype(str).str.lower().str.strip()
    if 'drug' in pubchem_df.columns:
        pubchem_df['drug'] = pubchem_df['drug'].astype(str).str.lower().str.strip()
        
    if 'genome_id' in amr_df.columns:
        amr_df['genome_id'] = amr_df['genome_id'].astype(str)
    if 'genome_id' in gene_df.columns:
        gene_df['genome_id'] = gene_df['genome_id'].astype(str)

    # Filter & Label
    valid_phenotypes = ["Resistant", "Susceptible", "resistant", "susceptible"]
    if 'resistant_phenotype' in amr_df.columns:
        amr_df = amr_df[amr_df['resistant_phenotype'].str.title().isin(["Resistant", "Susceptible"])]
        amr_df['label'] = amr_df['resistant_phenotype'].str.title().map({"Susceptible": 0, "Resistant": 1})

    # Gene Matrix
    print("Creating gene matrix...")
    gene_matrix = pd.crosstab(gene_df['genome_id'], gene_df['gene'])
    gene_matrix = (gene_matrix > 0).astype(int).reset_index()

    # Merge Datasets
    print("Merging datasets...")
    merged_df = pd.merge(amr_df, gene_matrix, on="genome_id", how="inner")
    merged_df = pd.merge(merged_df, pubchem_df, left_on="antibiotic", right_on="drug", how="inner")

    # Feature Selection
    cols_to_drop = [
        'genome_name', 'resistant_phenotype', 'drug', 'canonicalsmiles', 
        'antibiotic', 'measurement_sign', 'measurement_units', 
        'laboratory_typing_method', 'testing_standard', 
        'computational_method', 'evidence', 'pmid', 'genome_id'
    ]
    # Drop them if they exist in the dataframe
    merged_df = merged_df.drop(columns=[col for col in cols_to_drop if col in merged_df.columns])

    # Feature Engineering
    print("Engineering biological features...")
    
    # Define a helper to find case-insensitive matching columns
    def get_gene_col(gene_name):
        for col in merged_df.columns:
            if str(col).strip().lower() == gene_name.strip().lower():
                return col
        return None

    col_gyrA = get_gene_col('gyrA')
    col_parC = get_gene_col('parC')
    col_parE = get_gene_col('parE')
    col_mexAB = get_gene_col('MexAB-OprM')
    col_acrAB = get_gene_col('AcrAB-TolC')
    col_soxS = get_gene_col('soxS')
    col_msbA = get_gene_col('msbA')

    # 1. Important Gene Count
    important_genes = [col_gyrA, col_parC, col_mexAB, col_soxS, col_msbA]
    valid_important = [col for col in important_genes if col is not None]
    if valid_important:
        merged_df['ImportantGeneCount'] = merged_df[valid_important].sum(axis=1)
    else:
        merged_df['ImportantGeneCount'] = 0

    # 2. Mechanism-Level Pathway Scores
    target_mutation_genes = [col_gyrA, col_parC, col_parE]
    valid_target = [col for col in target_mutation_genes if col is not None]
    merged_df['TargetMutationScore'] = merged_df[valid_target].sum(axis=1) if valid_target else 0

    efflux_genes = [col_mexAB, col_acrAB]
    valid_efflux = [col for col in efflux_genes if col is not None]
    merged_df['EffluxPumpScore'] = merged_df[valid_efflux].sum(axis=1) if valid_efflux else 0

    merged_df['RegulatorScore'] = merged_df[col_soxS] if col_soxS is not None else 0
    merged_df['MembraneScore'] = merged_df[col_msbA] if col_msbA is not None else 0

    # 3. Resistance Prior Score
    # Placeholder stats dict (to be updated by user later)
    stats_dict = {
        'gyrA': {'Difference': 1.5, 'p_value': 0.001},
        'parC': {'Difference': 1.2, 'p_value': 0.005},
        'MexAB-OprM': {'Difference': 0.8, 'p_value': 0.01},
        'soxS': {'Difference': 0.5, 'p_value': 0.05},
        'msbA': {'Difference': 0.6, 'p_value': 0.02}
    }
    
    mapped_stats_dict = {}
    for gene, stats in stats_dict.items():
        mapped_col = get_gene_col(gene)
        if mapped_col:
            mapped_stats_dict[mapped_col] = stats
            
    merged_df['ResistanceScore'] = calculate_resistance_score(merged_df, mapped_stats_dict)

    # Final Cleanup: Keep only int64 and float64 dtypes, and fill NaN with 0
    numeric_df = merged_df.select_dtypes(include=['int64', 'float64'])
    
    # Label is created as int/float, ensure we don't drop it. 
    # If there are any missing columns or if label was boolean, ensure it's kept.
    if 'label' not in numeric_df.columns and 'label' in merged_df.columns:
         numeric_df['label'] = merged_df['label'].astype(int)

    numeric_df = numeric_df.fillna(0)
    
    return numeric_df

def split_and_scale(df):
    if 'label' not in df.columns:
        raise ValueError("Column 'label' not found in dataset for splitting.")
        
    X = df.drop(columns=['label'])
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
