import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, matthews_corrcoef
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from src.models import train_neural_network
import warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

def evaluate_predictions(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred)
    }

def print_metrics(name, met):
    print(f"\n--- {name} Results ---")
    for k, v in met.items():
        print(f"{k}: {v:.4f}")

def get_subset(df, subset_type):
    if subset_type == "A":
        # Mutation features only + label
        cols = [c for c in df.columns if c.startswith('MUT_') or c.startswith('GENE_') or c == 'label']
    else:
        # All features (Original + Mutations)
        cols = list(df.columns)
        
    cols = [c for c in cols if c != 'genome_id'] # drop genome_id for training
    return df[cols].copy()

def train_and_eval(X_train, y_train, X_test, y_test, model_type):
    if model_type == "MLP":
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_train)
        X_te_scaled = scaler.transform(X_test)
        tf.keras.backend.clear_session()
        model = train_neural_network(X_tr_scaled, y_train)
        prob = model.predict(X_te_scaled, verbose=0).flatten()
        pred = (prob > 0.5).astype(int)
    elif model_type == "XGB":
        model = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
    elif model_type == "LGBM":
        model = LGBMClassifier(n_estimators=100, random_state=42, verbosity=-1)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
    elif model_type == "RF":
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
    
    return evaluate_predictions(y_test, pred, prob)

def run_pipeline():
    print("Loading full aligned dataset and fixed indices...")
    df = pd.read_csv("data/processed/final_full_dataset.csv", dtype={'genome_id': str}, low_memory=False)
    train_idx_df = pd.read_csv("data/processed/train_indices_full.csv", dtype={'genome_id': str})
    test_idx_df = pd.read_csv("data/processed/test_indices_full.csv", dtype={'genome_id': str})
    
    train_ids = set(train_idx_df['genome_id'])
    test_ids = set(test_idx_df['genome_id'])
    
    train_mask = df['genome_id'].isin(train_ids)
    test_mask = df['genome_id'].isin(test_ids)
    
    datasets = {
        "A (Mutations Only)": get_subset(df, "A"),
        "B (Original + Mutations)": get_subset(df, "B")
    }
    
    models = ["XGB", "LGBM", "RF", "MLP"]
    
    all_results = []
    
    print("\n--- PHASE 7: Benchmark Models Training and Evaluation ---")
    for ds_name, ds in datasets.items():
        print(f"\nEvaluating Dataset {ds_name} with shape {ds.shape}")
        
        y_train = ds[train_mask]['label'].values
        X_train = ds[train_mask].drop(columns=['label']).values.astype(np.float32)
        
        y_test = ds[test_mask]['label'].values
        X_test = ds[test_mask].drop(columns=['label']).values.astype(np.float32)
        
        for model in models:
            metrics = train_and_eval(X_train, y_train, X_test, y_test, model)
            print_metrics(f"{model} on Dataset {ds_name}", metrics)
            
            row = {"Dataset": ds_name, "Model": model}
            row.update(metrics)
            all_results.append(row)
            
    res_df = pd.DataFrame(all_results)
    res_df.to_csv("data/processed/final_validation_results_full.csv", index=False)
    
    print("\n--- PHASE 8: 5-Fold Cross Validation ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    cv_results = []
    for ds_name, ds in datasets.items():
        print(f"\nRunning CV for Dataset {ds_name}...")
        y_all = ds['label'].values
        X_all = ds.drop(columns=['label']).values.astype(np.float32)
        
        for model in models:
            print(f"  Cross-validating {model}...")
            fold_metrics = []
            for tr_idx, te_idx in skf.split(X_all, y_all):
                X_tr, X_te = X_all[tr_idx], X_all[te_idx]
                y_tr, y_te = y_all[tr_idx], y_all[te_idx]
                
                metrics = train_and_eval(X_tr, y_tr, X_te, y_te, model)
                fold_metrics.append(metrics)
                
            accs = [m['Accuracy'] for m in fold_metrics]
            roc = [m['ROC-AUC'] for m in fold_metrics]
            pr = [m['PR-AUC'] for m in fold_metrics]
            mcc = [m['MCC'] for m in fold_metrics]
            
            print(f"    {model} Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
            print(f"    {model} ROC-AUC:  {np.mean(roc):.4f} ± {np.std(roc):.4f}")
            print(f"    {model} PR-AUC:   {np.mean(pr):.4f} ± {np.std(pr):.4f}")
            print(f"    {model} MCC:      {np.mean(mcc):.4f} ± {np.std(mcc):.4f}")
            
            cv_results.append({
                "Dataset": ds_name,
                "Model": model,
                "Accuracy_Mean": np.mean(accs), "Accuracy_Std": np.std(accs),
                "ROC-AUC_Mean": np.mean(roc), "ROC-AUC_Std": np.std(roc),
                "PR-AUC_Mean": np.mean(pr), "PR-AUC_Std": np.std(pr),
                "MCC_Mean": np.mean(mcc), "MCC_Std": np.std(mcc)
            })
            
    cv_df = pd.DataFrame(cv_results)
    cv_df.to_csv("data/processed/cv_results_full.csv", index=False)

if __name__ == '__main__':
    run_pipeline()
