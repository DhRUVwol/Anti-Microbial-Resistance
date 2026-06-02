import pandas as pd
import scipy.stats as stats
from xgboost import XGBClassifier
import numpy as np

def run_analysis():
    print("Loading 1000-genome dataset with mutations...")
    df = pd.read_csv("./data/processed/amr_1000_with_mutations.csv")
    
    # Identify mutation columns
    mut_cols = [c for c in df.columns if c.startswith("MUT_") or c.startswith("GENE_")]
    
    print(f"Total isolates in cohort: {len(df)}")
    resistant_count = df['label'].sum()
    susceptible_count = len(df) - resistant_count
    print(f"Resistant: {resistant_count}, Susceptible: {susceptible_count}\n")
    
    results = []
    
    print("--- Phase 5: Statistical Validation (Fisher's Exact Test) ---")
    for feature in mut_cols:
        a = len(df[(df[feature] == 1) & (df['label'] == 1)])
        b = len(df[(df[feature] == 1) & (df['label'] == 0)])
        c = len(df[(df[feature] == 0) & (df['label'] == 1)])
        d = len(df[(df[feature] == 0) & (df['label'] == 0)])
        
        freq_res = a / resistant_count if resistant_count > 0 else 0
        freq_sus = b / susceptible_count if susceptible_count > 0 else 0
        
        if (a + b) == 0:
            continue
            
        contingency_table = [[a, b], [c, d]]
        odds_ratio, p_value = stats.fisher_exact(contingency_table)
        
        results.append({
            "Feature": feature,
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
        print(results_df.head(15).to_string(index=False))
        out_path = "./data/processed/validation_results_1000.csv"
        results_df.to_csv(out_path, index=False)
        print(f"\nSaved statistical results to {out_path}\n")
    
    print("--- Phase 6: XGBoost Feature Importance ---")
    # Drop identifying columns and target
    drop_cols = ['genome_id', 'taxon_id', 'genome_name', 'antibiotic', 'resistant_phenotype', 
                 'measurement', 'measurement_sign', 'measurement_value', 'measurement_unit',
                 'laboratory_typing_method', 'laboratory_typing_method_version', 'laboratory_typing_platform',
                 'vendor', 'testing_standard', 'testing_standard_year', 'computational_method',
                 'computational_method_version', 'computational_method_performance', 'evidence',
                 'source', 'pubmed', 'label']
                 
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['label']
    
    print(f"Training XGBoost on {X.shape[1]} features...")
    model = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=5, 
        random_state=42, 
        use_label_encoder=False, 
        eval_metric='logloss'
    )
    model.fit(X, y)
    
    # Get importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    top_n = 20
    print(f"\nTop {top_n} Features by XGBoost Importance:")
    
    xgb_results = []
    for i in range(top_n):
        feat_name = X.columns[indices[i]]
        importance_val = importances[indices[i]]
        print(f"{i+1}. {feat_name}: {importance_val:.4f}")
        xgb_results.append({
            "Feature": feat_name,
            "Importance": importance_val
        })
        
    pd.DataFrame(xgb_results).to_csv("./data/processed/xgboost_importance_1000.csv", index=False)

if __name__ == "__main__":
    run_analysis()
