import os
import pandas as pd

def parse_amrfinder_outputs():
    print("Starting Phase 4: Mutation Feature Generation...")
    in_dir = "./data/amrfinder_outputs_full"
    
    if not os.path.exists(in_dir):
        print(f"Error: {in_dir} does not exist.")
        return
        
    files = [f for f in os.listdir(in_dir) if f.endswith(".tsv")]
    total = len(files)
    print(f"Found {total} AMRFinderPlus TSV outputs to parse.")
    
    data = []
    
    for count, file in enumerate(files):
        genome_id = file.replace("_amr.tsv", "")
        genome_data = {"genome_id": genome_id}
        
        file_path = os.path.join(in_dir, file)
        
        if os.path.getsize(file_path) == 0:
            data.append(genome_data)
            continue
            
        try:
            df = pd.read_csv(file_path, sep="\t")
            
            if "Subtype" in df.columns and "Element symbol" in df.columns:
                for _, row in df.iterrows():
                    subtype = row.get("Subtype", "")
                    element_symbol = row.get("Element symbol", "")
                    
                    if pd.isna(element_symbol) or not str(element_symbol).strip():
                        continue
                        
                    feature_name = str(element_symbol).replace(" ", "_")
                    
                    # Capture Point Mutations
                    if "POINT" in str(subtype).upper():
                        if not feature_name.startswith("MUT_"):
                            feature_name = "MUT_" + feature_name
                        genome_data[feature_name] = 1
                    # Capture All Acquired AMR Genes
                    elif "AMR" in str(subtype).upper() or str(subtype) == "":
                        # Capture as GENE_
                        if not feature_name.startswith("GENE_"):
                            feature_name = "GENE_" + feature_name
                        genome_data[feature_name] = 1
                        
            data.append(genome_data)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            
        if (count + 1) % 500 == 0:
            print(f"Parsed {count + 1}/{total} files...")
            
    # Create final DataFrame
    print("Constructing full feature matrix...")
    df_features = pd.DataFrame(data)
    
    # Fill NAs with 0
    df_features = df_features.fillna(0)
    
    out_file = "data/processed/mutation_features_full.csv"
    df_features.to_csv(out_file, index=False)
    
    # Report
    mut_cols = [c for c in df_features.columns if c.startswith('MUT_')]
    gene_cols = [c for c in df_features.columns if c.startswith('GENE_')]
    
    print("\n--- Phase 4: Mutation Parsing Report ---")
    print(f"Total genomes parsed: {len(df_features)}")
    print(f"Number of mutation features (MUT_): {len(mut_cols)}")
    print(f"Number of AMR gene features (GENE_): {len(gene_cols)}")
    print(f"Total new features discovered: {len(mut_cols) + len(gene_cols)}")
    print(f"Saved binary feature matrix to {out_file}")

if __name__ == "__main__":
    parse_amrfinder_outputs()
