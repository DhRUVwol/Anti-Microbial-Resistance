import pandas as pd
import numpy as np

def prep_full_cohort():
    print("Loading full dataset...")
    df = pd.read_csv("data/processed/merged_df_dataset.csv", dtype={'genome_id': str}, low_memory=False)
    
    total_isolates = len(df)
    
    # Extract unique genome_ids
    unique_genomes = df['genome_id'].dropna().unique()
    total_unique = len(unique_genomes)
    
    # Save to genome_ids_full.txt
    with open("genome_ids_full.txt", "w") as f:
        for gid in unique_genomes:
            f.write(f"{gid}\n")
            
    res_count = df['label'].sum()
    sus_count = total_isolates - res_count
    
    print("\n--- Phase 1: Full Cohort Summary ---")
    print(f"Total isolates in dataset: {total_isolates}")
    print(f"Total UNIQUE genome_ids: {total_unique}")
    print(f"Resistant count (Overall): {res_count} ({res_count/total_isolates*100:.1f}%)")
    print(f"Susceptible count (Overall): {sus_count} ({sus_count/total_isolates*100:.1f}%)")
    print("Saved to genome_ids_full.txt")

if __name__ == "__main__":
    prep_full_cohort()
