import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

def run_feature_importance():
    print("Loading aligned dataset...")
    df = pd.read_csv("./data/processed/final_aligned_dataset.csv", dtype={'genome_id': str}, low_memory=False)
    
    y = df['label'].values
    X_df = df.drop(columns=['label', 'genome_id'])
    cols = list(X_df.columns)
    X = X_df.values.astype(np.float32)
    
    print(f"Training XGBoost on {X.shape[1]} features (Dataset C)...")
    xgb = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    xgb.fit(X, y)
    
    importances = xgb.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n--- PHASE 8: XGBoost Feature Importance Audit ---")
    print("Top 50 features:")
    
    targets = ['MUT_parC_S80I', 'MUT_gyrA_D87N', 'MUT_gyrA_S83L', 'MUT_parE_S458A', "GENE_aac(6')-Ib-cr5"]
    target_ranks = {}
    
    for i in range(50):
        feat = cols[indices[i]]
        imp = importances[indices[i]]
        print(f"{i+1}. {feat} ({imp:.4f})")
        if feat in targets:
            target_ranks[feat] = i + 1
            
    for t in targets:
        if t not in target_ranks:
            try:
                idx = cols.index(t)
                rank = list(indices).index(idx) + 1
                target_ranks[t] = rank
            except ValueError:
                target_ranks[t] = "Not Found"
                
    print("\nTarget Ranks:")
    for k, v in target_ranks.items():
        print(f"{k}: {v}")
        
if __name__ == '__main__':
    run_feature_importance()
