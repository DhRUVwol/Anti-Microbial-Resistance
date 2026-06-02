import os
import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, matthews_corrcoef

# Import MLP from existing models module
from src.models import train_neural_network

def prepare_data(df):
    # Separate label
    y = df['label'].values
    
    # Drop target column and 'genome_id'
    drop_cols = ['label', 'genome_id']
    X_df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # Dynamically drop all string/object columns (non-numeric features)
    non_numeric_cols = X_df.select_dtypes(include=['object', 'string', 'category']).columns
    X_df = X_df.drop(columns=non_numeric_cols)
    
    # Fill any remaining NaNs with 0
    X_df = X_df.fillna(0)
    
    # Convert all columns to float32 for TensorFlow compatibility
    X = X_df.astype(np.float32).values
    
    return X, y, list(X_df.columns)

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

def print_metrics(name, metrics):
    print(f"\n--- {name} Results ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

def run_statistical_validation(merged_df, original_df):
    print("\n==============================================")
    print("Part 1: Statistical Validation of Mutations")
    print("==============================================")
    
    # Identify which columns are mutations
    mut_cols = [c for c in merged_df.columns if c not in original_df.columns]
    
    resistant_count = merged_df['label'].sum()
    susceptible_count = len(merged_df) - resistant_count
    
    results = []
    for feature in mut_cols:
        a = len(merged_df[(merged_df[feature] == 1) & (merged_df['label'] == 1)])
        b = len(merged_df[(merged_df[feature] == 1) & (merged_df['label'] == 0)])
        c = len(merged_df[(merged_df[feature] == 0) & (merged_df['label'] == 1)])
        d = len(merged_df[(merged_df[feature] == 0) & (merged_df['label'] == 0)])
        
        freq_res = a / resistant_count if resistant_count > 0 else 0
        freq_sus = b / susceptible_count if susceptible_count > 0 else 0
        
        if (a + b) == 0:
            continue
            
        contingency_table = [[a, b], [c, d]]
        odds_ratio, p_value = stats.fisher_exact(contingency_table)
        
        results.append({
            "Mutation/Gene": feature,
            "Freq_Resistant": f"{freq_res*100:.1f}%",
            "Freq_Susceptible": f"{freq_sus*100:.1f}%",
            "Odds_Ratio": odds_ratio,
            "P_Value": p_value
        })
        
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values(by="P_Value", ascending=True).head(20)
        print("\nTop 20 Most Predictive New Mutations:")
        print(results_df.to_string(index=False))
    
    return mut_cols

def compare_models():
    print("\n==============================================")
    print("Part 2: MLP Model A/B Testing")
    print("==============================================")
    
    original_df = pd.read_csv("sampled_1000.csv", dtype={'genome_id': str}, low_memory=False)
    merged_df = pd.read_csv("./data/processed/amr_1000_with_mutations.csv", dtype={'genome_id': str}, low_memory=False)
    
    mut_cols = run_statistical_validation(merged_df, original_df)
    
    print("\nPreparing Model A (Original Features)...")
    X_orig, y_orig, orig_cols = prepare_data(original_df)
    
    print("Preparing Model B (Original + Mutation Features)...")
    X_mut, y_mut, mut_cols_all = prepare_data(merged_df)
    
    # Split using same random state
    X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(X_orig, y_orig, test_size=0.2, random_state=42)
    X_train_mut, X_test_mut, y_train_mut, y_test_mut = train_test_split(X_mut, y_mut, test_size=0.2, random_state=42)
    
    # Scale
    scaler_orig = StandardScaler()
    X_train_orig = scaler_orig.fit_transform(X_train_orig)
    X_test_orig = scaler_orig.transform(X_test_orig)
    
    scaler_mut = StandardScaler()
    X_train_mut = scaler_mut.fit_transform(X_train_mut)
    X_test_mut = scaler_mut.transform(X_test_mut)
    
    # Train Model A
    print("\n--- Training Model A (Original Features) ---")
    model_a = train_neural_network(X_train_orig, y_train_orig)
    
    # Evaluate Model A
    prob_a = model_a.predict(X_test_orig).flatten()
    pred_a = (prob_a > 0.5).astype(int)
    metrics_a = evaluate_predictions(y_test_orig, pred_a, prob_a)
    
    # Train Model B
    print("\n--- Training Model B (Original + Mutations) ---")
    model_b = train_neural_network(X_train_mut, y_train_mut)
    
    # Evaluate Model B
    prob_b = model_b.predict(X_test_mut).flatten()
    pred_b = (prob_b > 0.5).astype(int)
    metrics_b = evaluate_predictions(y_test_mut, pred_b, prob_b)
    
    print_metrics("Model A (Original)", metrics_a)
    print_metrics("Model B (Original + Mutations)", metrics_b)
    
    print("\n==============================================")
    print("Performance Delta (Model B - Model A)")
    print("==============================================")
    for k in metrics_a.keys():
        diff = metrics_b[k] - metrics_a[k]
        sign = "+" if diff > 0 else ""
        print(f"{k}: {sign}{diff:.4f}")

if __name__ == "__main__":
    compare_models()
