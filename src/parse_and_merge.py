import os
import pandas as pd

def parse_and_merge():
    print("Parsing AMRFinder outputs...")
    in_dir = "./data/processed/amrfinder_1000_output"
    
    if not os.path.exists(in_dir):
        print(f"Error: {in_dir} does not exist.")
        return
        
    files = [f for f in os.listdir(in_dir) if f.endswith(".tsv")]
    print(f"Found {len(files)} TSV files.")
    
    data = []
    
    for file in files:
        genome_id = file.replace("_amr.tsv", "")
        genome_data = {"genome_id": genome_id}
        
        file_path = os.path.join(in_dir, file)
        
        try:
            df = pd.read_csv(file_path, sep="\t")
            
            if "Subtype" in df.columns and "Element symbol" in df.columns:
                for _, row in df.iterrows():
                    subtype = row.get("Subtype", "")
                    element_symbol = row.get("Element symbol", "")
                    drug_class = row.get("Class", "")
                    
                    # Clean feature name
                    feature_name = str(element_symbol).replace(" ", "_")
                    
                    # Capture Point Mutations
                    if pd.notna(subtype) and "POINT" in str(subtype).upper():
                        if not feature_name.startswith("MUT_"):
                            feature_name = "MUT_" + feature_name
                        genome_data[feature_name] = 1
                    # Capture Acquired Quinolone Genes
                    elif pd.notna(drug_class) and ("QUINOLONE" in str(drug_class).upper() or "FLUOROQUINOLONE" in str(drug_class).upper()):
                        if not feature_name.startswith("GENE_"):
                            feature_name = "GENE_" + feature_name
                        genome_data[feature_name] = 1
        except pd.errors.EmptyDataError:
            # File is empty, meaning no mutations found, skip safely
            pass
        except Exception as e:
            print(f"Error parsing {file}: {e}")
            
        data.append(genome_data)
        
    # Convert list of dicts to DataFrame
    mutation_df = pd.DataFrame(data)
    
    # Fill missing mutations with 0
    mutation_df = mutation_df.fillna(0)
    
    # Convert all mutation columns to int
    for col in mutation_df.columns:
        if col != "genome_id":
            mutation_df[col] = mutation_df[col].astype(int)
            
    print(f"Generated mutation matrix with shape {mutation_df.shape}")
    
    # Now merge with the original sampled_1000.csv
    print("Merging with original 1000 genome sample features...")
    try:
        original_df = pd.read_csv("sampled_1000.csv", dtype={'genome_id': str})
    except FileNotFoundError:
        print("Error: sampled_1000.csv not found.")
        return
        
    # Ensure genome_id in mutation_df is string
    mutation_df['genome_id'] = mutation_df['genome_id'].astype(str)
    
    # Inner merge (so we only keep genomes that successfully downloaded and processed)
    merged_df = pd.merge(original_df, mutation_df, on="genome_id", how="inner")
    
    # Fill NA for mutations in case some didn't merge perfectly
    mut_cols = [c for c in mutation_df.columns if c != "genome_id"]
    merged_df[mut_cols] = merged_df[mut_cols].fillna(0).astype(int)
    
    out_path = "./data/processed/amr_1000_with_mutations.csv"
    merged_df.to_csv(out_path, index=False)
    
    print(f"Successfully generated merged dataset: {out_path}")
    print(f"Final Merged Shape: {merged_df.shape}")
    print(f"Total Mutation Features Added: {len(mut_cols)}")

if __name__ == "__main__":
    parse_and_merge()
