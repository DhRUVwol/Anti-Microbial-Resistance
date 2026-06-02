import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import matplotlib.pyplot as plt
import shap
import warnings
warnings.filterwarnings('ignore')

def run_feature_importance():
    print("Loading aligned dataset...")
    df = pd.read_csv("data/processed/final_full_dataset.csv", dtype={'genome_id': str}, low_memory=False)
    
    # Dataset B (Original + Mutations)
    y = df['label'].values
    X_df = df.drop(columns=['label', 'genome_id'])
    cols = list(X_df.columns)
    X = X_df.values.astype(np.float32)
    
    targets = ['MUT_parC_S80I', 'MUT_gyrA_D87N', 'MUT_gyrA_S83L', 'MUT_parE_S458A', "GENE_aac(6')-Ib-cr5"]
    
    print(f"\n--- Training XGBoost on {X.shape[1]} features ---")
    xgb = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    xgb.fit(X, y)
    
    xgb_importances = xgb.feature_importances_
    xgb_indices = np.argsort(xgb_importances)[::-1]
    
    print("\n[XGBoost] Top 100 features:")
    for i in range(100):
        feat = cols[xgb_indices[i]]
        imp = xgb_importances[xgb_indices[i]]
        print(f"{i+1}. {feat} ({imp:.4f})")
        
    print("\n[XGBoost] Target Ranks:")
    for t in targets:
        try:
            idx = cols.index(t)
            rank = list(xgb_indices).index(idx) + 1
            print(f"{t}: {rank}")
        except ValueError:
            print(f"{t}: Not Found")
            
    print(f"\n--- Training LightGBM on {X.shape[1]} features ---")
    lgbm = LGBMClassifier(n_estimators=100, random_state=42, verbosity=-1)
    lgbm.fit(X, y)
    
    lgbm_importances = lgbm.feature_importances_
    lgbm_indices = np.argsort(lgbm_importances)[::-1]
    
    print("\n[LightGBM] Top 100 features:")
    for i in range(100):
        feat = cols[lgbm_indices[i]]
        imp = lgbm_importances[lgbm_indices[i]]
        print(f"{i+1}. {feat} ({imp})")
        
    print("\n[LightGBM] Target Ranks:")
    for t in targets:
        try:
            idx = cols.index(t)
            rank = list(lgbm_indices).index(idx) + 1
            print(f"{t}: {rank}")
        except ValueError:
            print(f"{t}: Not Found")

    print("\nGenerating SHAP summary plot for XGBoost...")
    try:
        explainer = shap.TreeExplainer(xgb)
        # Calculate shap values for a subset (e.g. 1000 random samples) to save memory/time
        np.random.seed(42)
        sample_idx = np.random.choice(X.shape[0], min(X.shape[0], 1000), replace=False)
        X_sample = X_df.iloc[sample_idx]
        shap_values = explainer.shap_values(X_sample)
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig("data/processed/shap_summary_xgb.png", dpi=300)
        print("Saved SHAP plot to data/processed/shap_summary_xgb.png")
    except Exception as e:
        print(f"Failed to generate SHAP plot: {e}")

if __name__ == '__main__':
    run_feature_importance()
