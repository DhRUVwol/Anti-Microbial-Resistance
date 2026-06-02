import os
import pandas as pd

def parse_amrfinder_outputs():
    in_dir = "./data/processed/amrfinder_output"
    files = [f for f in os.listdir(in_dir) if f.endswith(".tsv")]
    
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
                    
                    # Both points and genes will be represented by their Element symbol
                    feature_name = str(element_symbol).replace(" ", "_")
                    
                    # Capture Point Mutations
                    if "POINT" in str(subtype).upper():
                        if not feature_name.startswith("MUT_"):
                            feature_name = "MUT_" + feature_name
                        genome_data[feature_name] = 1
                    # Capture Acquired Quinolone Genes
                    elif pd.notna(drug_class) and ("QUINOLONE" in str(drug_class).upper() or "FLUOROQUINOLONE" in str(drug_class).upper()):
                        if not feature_name.startswith("GENE_"):
                            feature_name = "GENE_" + feature_name
                        genome_data[feature_name] = 1
        except pd.errors.EmptyDataError:
            pass
        except Exception as e:
            print(f"Error parsing {file}: {e}")
            
        data.append(genome_data)
        
    feature_df = pd.DataFrame(data)
    feature_df = feature_df.fillna(0)
    
    for col in feature_df.columns:
        if col != "genome_id":
            feature_df[col] = feature_df[col].astype(int)
            
    output_path = "./data/processed/mutation_features.csv"
    feature_df.to_csv(output_path, index=False)
    print(f"Successfully generated mutation feature table: {output_path}")
    print(f"Shape: {feature_df.shape}")
    print(f"Features: {list(feature_df.columns)}")

if __name__ == "__main__":
    parse_amrfinder_outputs()
