import pandas as pd

def sample_1000():
    print("Starting Phase 1: Cohort Sampling (1000 Genomes)")
    
    # Load original full dataset
    df = pd.read_csv("data/processed/merged_df_dataset.csv", low_memory=False)
    
    # Stratified sampling
    try:
        resistant = df[df["label"] == 1].sample(500, random_state=42)
        susceptible = df[df["label"] == 0].sample(500, random_state=42)
    except ValueError as e:
        print(f"Error during sampling: {e}")
        # In case the dataset has less than 500 of either class
        r_count = len(df[df["label"] == 1])
        s_count = len(df[df["label"] == 0])
        print(f"Dataset has {r_count} Resistant and {s_count} Susceptible.")
        sample_size = min(500, r_count, s_count)
        resistant = df[df["label"] == 1].sample(sample_size, random_state=42)
        susceptible = df[df["label"] == 0].sample(sample_size, random_state=42)
        print(f"Adjusted sample size to {sample_size} per class.")
        
    sample_df = pd.concat([resistant, susceptible])
    
    out_csv = "sampled_1000.csv"
    out_txt = "genome_ids_1000.txt"
    
    sample_df.to_csv(out_csv, index=False)
    
    # Ensure genome IDs are clean strings without trailing decimals like .0 if parsed as float
    sample_df["genome_id"].astype(str).to_csv(out_txt, index=False, header=False)
    
    print("\n--- Summary Statistics ---")
    print(f"Total Isolates: {len(sample_df)}")
    print(f"Resistant Count: {len(sample_df[sample_df['label'] == 1])}")
    print(f"Susceptible Count: {len(sample_df[sample_df['label'] == 0])}")
    print(f"Unique Genome IDs: {sample_df['genome_id'].nunique()}")
    print(f"Saved: {out_csv}")
    print(f"Saved: {out_txt}")

if __name__ == "__main__":
    sample_1000()
