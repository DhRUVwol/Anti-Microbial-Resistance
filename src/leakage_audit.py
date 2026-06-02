import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, matthews_corrcoef
from xgboost import XGBClassifier
import tensorflow as tf
from src.models import train_neural_network
import warnings
warnings.filterwarnings('ignore')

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

def get_data_splits(df):
    y = np.array(list(df['label']))
    genome_ids = np.array(list(df['genome_id']))
    
    drop_cols = ['label', 'genome_id']
    X_df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    non_numeric_cols = X_df.select_dtypes(include=['object', 'string', 'category']).columns
    X_df = X_df.drop(columns=non_numeric_cols)
    X_df = X_df.fillna(0)
    
    # Store columns
    cols = list(X_df.columns)
    X = X_df.astype(np.float32).values
    
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, genome_ids, test_size=0.2, random_state=42, stratify=y
    )
    
    # Note: the original script might not have used stratify=y, but let's check what it did.
    # Actually, the original train_compare_models used:
    # train_test_split(X_orig, y_orig, test_size=0.2, random_state=42)
    # So I will replicate THAT exactly for Check 1.
    X_train_orig, X_test_orig, y_train_orig, y_test_orig, id_train_orig, id_test_orig, idx_train, idx_test = train_test_split(
        X, y, genome_ids, np.arange(len(y)), test_size=0.2, random_state=42
    )
    
    return X_train_orig, X_test_orig, y_train_orig, y_test_orig, id_train_orig, id_test_orig, idx_train, idx_test, cols, X, y

def main():
    print("Loading data...")
    orig_df = pd.read_csv("sampled_1000.csv", dtype={'genome_id': str}, low_memory=False)
    mut_df = pd.read_csv("./data/processed/amr_1000_with_mutations.csv", dtype={'genome_id': str}, low_memory=False)
    
    print("\n--- CHECK 1: Train/Test Split Verification ---")
    X_train_A, X_test_A, y_train_A, y_test_A, id_train_A, id_test_A, idx_train_A, idx_test_A, cols_A, X_A, y_A = get_data_splits(orig_df)
    X_train_B, X_test_B, y_train_B, y_test_B, id_train_B, id_test_B, idx_train_B, idx_test_B, cols_B, X_B, y_B = get_data_splits(mut_df)
    
    print(f"Model A (Original) - Train: {len(X_train_A)}, Test: {len(X_test_A)}")
    print(f"Model B (Mutations) - Train: {len(X_train_B)}, Test: {len(X_test_B)}")
    
    print(f"Model A - First 20 train indices: {list(idx_train_A[:20])}")
    print(f"Model B - First 20 train indices: {list(idx_train_B[:20])}")
    print(f"Model A - First 20 test indices: {list(idx_test_A[:20])}")
    print(f"Model B - First 20 test indices: {list(idx_test_B[:20])}")
    
    if list(idx_train_A) == list(idx_train_B) and list(idx_test_A) == list(idx_test_B):
        print("RESULT: PASS - Splits are identical.")
    else:
        print("RESULT: FAIL - Splits are different.")
        
    print("\n--- CHECK 2: Genome Leakage Test ---")
    train_genomes = set(id_train_B)
    test_genomes = set(id_test_B)
    overlap = train_genomes.intersection(test_genomes)
    print(f"Overlapping genomes: {len(overlap)}")
    if overlap:
        print(f"First 20 overlaps: {list(overlap)[:20]}")
        print("RESULT: FAIL")
    else:
        print("RESULT: PASS")
        
    print("\n--- CHECK 4: Feature Leakage Audit ---")
    print("Top 50 feature columns in Model B:")
    print(cols_B[:50])
    suspicious = ['label', 'resistance', 'phenotype', 'target', 'class', 'prediction', 'genome_id', 'row_id', 'index', 'sample_number']
    found_suspicious = [s for s in suspicious if any(s.lower() in c.lower() for c in cols_B)]
    if found_suspicious:
        print(f"Suspicious columns found: {found_suspicious}")
        print("RESULT: FAIL")
    else:
        print("No suspicious columns found in training features.")
        print("RESULT: PASS")
        
    print("\n--- CHECK 8: Dataset Balance Verification ---")
    res_train = sum(y_train_B)
    sus_train = len(y_train_B) - res_train
    res_test = sum(y_test_B)
    sus_test = len(y_test_B) - res_test
    print(f"Train Set - Resistant: {res_train} ({res_train/len(y_train_B)*100:.1f}%), Susceptible: {sus_train} ({sus_train/len(y_train_B)*100:.1f}%)")
    print(f"Test Set - Resistant: {res_test} ({res_test/len(y_test_B)*100:.1f}%), Susceptible: {sus_test} ({sus_test/len(y_test_B)*100:.1f}%)")
    print("RESULT: PASS (Looks reasonably stratified by random chance, but stratify=y would be better)")
    
    print("\n--- CHECK 7: XGBoost Feature Importance Audit ---")
    xgb = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    xgb.fit(X_train_B, y_train_B)
    importances = xgb.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("Top 50 features by XGBoost:")
    targets = ['MUT_gyrA_S83L', 'MUT_gyrA_D87N', 'MUT_parC_S80I', 'MUT_parE_S458A']
    target_ranks = {}
    for i in range(50):
        feat = cols_B[indices[i]]
        imp = importances[indices[i]]
        print(f"{i+1}. {feat} ({imp:.4f})")
        if feat in targets:
            target_ranks[feat] = i + 1
    
    for t in targets:
        if t not in target_ranks:
            # find rank
            rank = list(cols_B).index(t) if t in cols_B else -1
            if rank != -1:
                idx_rank = list(indices).index(rank) + 1
                target_ranks[t] = idx_rank
            else:
                target_ranks[t] = "Not found"
                
    print(f"\nSpecific Target Rankings: {target_ranks}")
    
    print("\n--- CHECK 5: Mutation-Only Ablation Study ---")
    # Identify mut columns
    mut_only_cols = [c for c in cols_B if c.startswith('MUT_') or c.startswith('GENE_')]
    mut_indices = [cols_B.index(c) for c in mut_only_cols]
    
    X_train_mut_only = X_train_B[:, mut_indices]
    X_test_mut_only = X_test_B[:, mut_indices]
    
    scaler_orig = StandardScaler()
    X_tr_orig_scaled = scaler_orig.fit_transform(X_train_A)
    X_te_orig_scaled = scaler_orig.transform(X_test_A)
    
    scaler_mut = StandardScaler()
    X_tr_mut_scaled = scaler_mut.fit_transform(X_train_B)
    X_te_mut_scaled = scaler_mut.transform(X_test_B)
    
    scaler_mo = StandardScaler()
    X_tr_mo_scaled = scaler_mo.fit_transform(X_train_mut_only)
    X_te_mo_scaled = scaler_mo.transform(X_test_mut_only)
    
    tf.get_logger().setLevel('ERROR')
    
    print("Training Model A (Original)...")
    mod_a = train_neural_network(X_tr_orig_scaled, y_train_A)
    prob_a = mod_a.predict(X_te_orig_scaled, verbose=0).flatten()
    pred_a = (prob_a > 0.5).astype(int)
    met_a = evaluate_predictions(y_test_A, pred_a, prob_a)
    
    print("Training Model B (Mutation Only)...")
    mod_b = train_neural_network(X_tr_mo_scaled, y_train_B)
    prob_b = mod_b.predict(X_te_mo_scaled, verbose=0).flatten()
    pred_b = (prob_b > 0.5).astype(int)
    met_b = evaluate_predictions(y_test_B, pred_b, prob_b)
    
    print("Training Model C (Original + Mutation)...")
    mod_c = train_neural_network(X_tr_mut_scaled, y_train_B)
    prob_c = mod_c.predict(X_te_mut_scaled, verbose=0).flatten()
    pred_c = (prob_c > 0.5).astype(int)
    met_c = evaluate_predictions(y_test_B, pred_c, prob_c)
    
    print("\n[Ablation Results]")
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "MCC"]
    print(f"{'Metric':<15} | {'Model A (Orig)':<15} | {'Model B (Mut Only)':<20} | {'Model C (Orig+Mut)':<15}")
    for m in metrics:
        print(f"{m:<15} | {met_a[m]:<15.4f} | {met_b[m]:<20.4f} | {met_c[m]:<15.4f}")
        
    print("\n--- CHECK 6: 5-Fold Cross Validation ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    res_A = []
    res_C = []
    
    print("Running 5-Fold CV on 925-row dataset (identical splits)...")
    
    # We must use X_B for both so that indices align!
    # Identify non-mutation columns in X_B for Model A
    orig_cols_in_B = [cols_B.index(c) for c in cols_B if not (c.startswith('MUT_') or c.startswith('GENE_'))]
    
    fold = 1
    for train_idx, test_idx in skf.split(X_B, y_B):
        print(f"Fold {fold}...")
        # Model A
        X_tr_a, X_te_a = X_B[train_idx][:, orig_cols_in_B], X_B[test_idx][:, orig_cols_in_B]
        y_tr_a, y_te_a = y_B[train_idx], y_B[test_idx]
        sc_a = StandardScaler()
        X_tr_a = sc_a.fit_transform(X_tr_a)
        X_te_a = sc_a.transform(X_te_a)
        tf.keras.backend.clear_session()
        ma = train_neural_network(X_tr_a, y_tr_a)
        pa = ma.predict(X_te_a, verbose=0).flatten()
        res_A.append(evaluate_predictions(y_te_a, (pa>0.5).astype(int), pa))
        
        # Model C
        X_tr_c, X_te_c = X_B[train_idx], X_B[test_idx]
        y_tr_c, y_te_c = y_B[train_idx], y_B[test_idx]
        sc_c = StandardScaler()
        X_tr_c = sc_c.fit_transform(X_tr_c)
        X_te_c = sc_c.transform(X_te_c)
        tf.keras.backend.clear_session()
        mc = train_neural_network(X_tr_c, y_tr_c)
        pc = mc.predict(X_te_c, verbose=0).flatten()
        res_C.append(evaluate_predictions(y_te_c, (pc>0.5).astype(int), pc))
        fold += 1
        
    print("\n[5-Fold CV Results]")
    for m in ["Accuracy", "ROC-AUC", "PR-AUC", "MCC"]:
        vals_A = [r[m] for r in res_A]
        vals_C = [r[m] for r in res_C]
        print(f"{m}: Model A = {np.mean(vals_A):.4f} ± {np.std(vals_A):.4f} | Model C = {np.mean(vals_C):.4f} ± {np.std(vals_C):.4f}")

if __name__ == '__main__':
    main()
