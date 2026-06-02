import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def align_and_clean_full():
    print("Loading original dataset...")
    df_orig = pd.read_csv("data/processed/merged_df_dataset.csv", dtype={'genome_id': str}, low_memory=False)
    
    print("Loading mutation features...")
    df_mut = pd.read_csv("data/processed/mutation_features_full.csv", dtype={'genome_id': str}, low_memory=False)
    
    # Columns to drop to remove ALL target leakage
    leakage_cols = [
        'resistant_phenotype', 'measurement', 'measurement_sign', 
        'measurement_value', 'measurement_unit', 'laboratory_typing_method', 
        'laboratory_typing_method_version', 'laboratory_typing_platform', 
        'vendor', 'testing_standard', 'testing_standard_year', 
        'computational_method', 'computational_method_version', 
        'computational_method_performance', 'evidence', 'source', 'pubmed',
        'genome_name', 'antibiotic'
    ]
    
    # Drop them from df_orig if they exist
    df_orig = df_orig.drop(columns=[c for c in leakage_cols if c in df_orig.columns])
    
    print("\n--- Removed Leakage Columns ---")
    for c in leakage_cols:
        print(f"- {c} (Reason: Phenotype/Testing Leakage)")
        
    print("Performing INNER JOIN on genome_id...")
    df_final = pd.merge(df_orig, df_mut, on='genome_id', how='inner')
    
    # Drop any remaining string columns except genome_id
    string_cols = df_final.select_dtypes(include=['object', 'string', 'category']).columns
    string_cols = [c for c in string_cols if c != 'genome_id']
    df_final = df_final.drop(columns=string_cols)
    
    # Fill NAs
    df_final = df_final.fillna(0)
    
    # Drop duplicates if any genome_id is duplicated
    df_final = df_final.drop_duplicates(subset=['genome_id'])
    
    out_path = "data/processed/final_full_dataset.csv"
    df_final.to_csv(out_path, index=False)
    print(f"\nSaved final aligned dataset to {out_path}")
    
    # Phase 6: Fixed Experimental Setup (ONE Train/Test Split)
    genome_ids = df_final['genome_id'].values
    y = df_final['label'].values
    
    print(f"\n--- Phase 5: Final Aligned Dataset Report ---")
    print(f"Final row count: {len(df_final)}")
    res_count = y.sum()
    sus_count = len(y) - res_count
    print(f"Resistant count: {res_count} ({res_count/len(y)*100:.1f}%)")
    print(f"Susceptible count: {sus_count} ({sus_count/len(y)*100:.1f}%)")
    
    print("\n--- Phase 6: Fixed Split Generation ---")
    # Generate exactly ONE Stratified split (80/20) with random_state 42
    train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    
    # Save the actual genome_ids to disk
    train_genomes = pd.DataFrame({'genome_id': genome_ids[train_idx]})
    test_genomes = pd.DataFrame({'genome_id': genome_ids[test_idx]})
    
    train_genomes.to_csv("data/processed/train_indices_full.csv", index=False)
    test_genomes.to_csv("data/processed/test_indices_full.csv", index=False)
    
    print(f"Saved Train set indices (N={len(train_idx)})")
    print(f"Saved Test set indices (N={len(test_idx)})")

if __name__ == '__main__':
    align_and_clean_full()
