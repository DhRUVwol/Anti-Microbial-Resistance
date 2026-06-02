import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def align_and_clean():
    print("Loading datasets...")
    df_orig = pd.read_csv("sampled_1000.csv", dtype={'genome_id': str}, low_memory=False)
    df_mut = pd.read_csv("./data/processed/amr_1000_with_mutations.csv", dtype={'genome_id': str}, low_memory=False)
    
    # Columns to drop to remove target leakage
    leakage_cols = [
        'resistant_phenotype', 'measurement', 'measurement_sign', 
        'measurement_value', 'measurement_unit', 'laboratory_typing_method', 
        'laboratory_typing_method_version', 'laboratory_typing_platform', 
        'vendor', 'testing_standard', 'testing_standard_year', 
        'computational_method', 'computational_method_version', 
        'computational_method_performance', 'evidence', 'source', 'pubmed',
        'genome_name', 'antibiotic'
    ]
    
    # Drop them if they exist in either dataframe
    df_orig = df_orig.drop(columns=[c for c in leakage_cols if c in df_orig.columns])
    df_mut = df_mut.drop(columns=[c for c in leakage_cols if c in df_mut.columns])
    
    # Identify non-mutation columns from original
    mut_prefix = ('MUT_', 'GENE_')
    
    # Inner join on genome_id and label
    # First, let's just make sure both have genome_id and label
    df_orig_features = df_orig.drop(columns=['label'])
    
    # Actually, df_mut already contains the original features because parse_and_merge.py merged them!
    # Let's verify. df_mut was created by merging sampled_1000.csv with mutation data.
    # So df_mut already HAS all the original columns. We just need to drop leakage from df_mut.
    
    df_final = df_mut.copy()
    
    # Double check if any string cols exist and drop them except genome_id
    string_cols = df_final.select_dtypes(include=['object', 'string', 'category']).columns
    string_cols = [c for c in string_cols if c != 'genome_id']
    df_final = df_final.drop(columns=string_cols)
    
    # Fill NAs
    df_final = df_final.fillna(0)
    
    # Drop duplicates if any genome_id is duplicated
    df_final = df_final.drop_duplicates(subset=['genome_id'])
    
    out_path = "./data/processed/final_aligned_dataset.csv"
    df_final.to_csv(out_path, index=False)
    print(f"\nSaved final aligned dataset to {out_path}")
    
    # Phase 3: Create Train/Test indices
    genome_ids = df_final['genome_id'].values
    y = df_final['label'].values
    
    print(f"Final aligned dataset row count: {len(df_final)}")
    res_count = y.sum()
    sus_count = len(y) - res_count
    print(f"Resistant count: {res_count} ({res_count/len(y)*100:.1f}%)")
    print(f"Susceptible count: {sus_count} ({sus_count/len(y)*100:.1f}%)")
    
    # Generate exactly ONE Stratified split
    train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    
    # We will save the actual genome_ids to disk to be absolutely safe
    train_genomes = pd.DataFrame({'genome_id': genome_ids[train_idx]})
    test_genomes = pd.DataFrame({'genome_id': genome_ids[test_idx]})
    
    train_genomes.to_csv("./data/processed/train_indices.csv", index=False)
    test_genomes.to_csv("./data/processed/test_indices.csv", index=False)
    
    print(f"Saved Train set indices (N={len(train_idx)})")
    print(f"Saved Test set indices (N={len(test_idx)})")
    
    # Let's print removed columns
    print("\n--- Removed Leakage Columns ---")
    for c in leakage_cols:
        print(f"- {c} (Reason: Phenotype/Testing Leakage)")
    for c in string_cols:
        print(f"- {c} (Reason: Non-numeric identifier/metadata)")

if __name__ == '__main__':
    align_and_clean()
