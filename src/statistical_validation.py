import pandas as pd
import scipy.stats as stats

def run_validation():
    print("Loading datasets...")
    mut_df = pd.read_csv("./data/processed/mutation_features.csv")
    label_df = pd.read_csv("./data/processed/merged_df_dataset.csv", usecols=["genome_id", "label"])
    
    # Merge datasets
    df = pd.merge(mut_df, label_df, on="genome_id", how="inner")
    
    print(f"Total isolates in validation cohort: {len(df)}")
    resistant_count = df['label'].sum()
    susceptible_count = len(df) - resistant_count
    print(f"Resistant: {resistant_count}, Susceptible: {susceptible_count}\n")
    
    feature_cols = [col for col in mut_df.columns if col != "genome_id"]
    
    results = []
    
    for feature in feature_cols:
        # Contingency table
        #                 Resistant(1)   Susceptible(0)
        # Mutation (1)         a              b
        # Wild-type (0)        c              d
        
        a = len(df[(df[feature] == 1) & (df['label'] == 1)])
        b = len(df[(df[feature] == 1) & (df['label'] == 0)])
        c = len(df[(df[feature] == 0) & (df['label'] == 1)])
        d = len(df[(df[feature] == 0) & (df['label'] == 0)])
        
        # Frequencies
        freq_res = a / resistant_count if resistant_count > 0 else 0
        freq_sus = b / susceptible_count if susceptible_count > 0 else 0
        
        # Only test if it appeared at least once
        if (a + b) == 0:
            continue
            
        contingency_table = [[a, b], [c, d]]
        
        # Fisher's Exact Test
        odds_ratio, p_value = stats.fisher_exact(contingency_table)
        
        results.append({
            "Mutation/Gene": feature,
            "Count_Resistant": a,
            "Count_Susceptible": b,
            "Freq_Resistant": f"{freq_res*100:.1f}%",
            "Freq_Susceptible": f"{freq_sus*100:.1f}%",
            "Odds_Ratio": odds_ratio,
            "P_Value": p_value
        })
        
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values(by="P_Value", ascending=True)
        print("=== Statistical Validation Results (Fisher's Exact Test) ===")
        print(results_df.to_string(index=False))
        
        # Save results
        out_path = "./data/processed/validation_results.csv"
        results_df.to_csv(out_path, index=False)
        print(f"\nSaved statistical results to {out_path}")
    else:
        print("No mutations found to validate.")

if __name__ == "__main__":
    run_validation()
