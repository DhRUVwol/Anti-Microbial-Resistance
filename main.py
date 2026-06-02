import os
from src.data_processing import load_datasets, process_data, split_and_scale
from src.models import train_random_forest, train_xgboost, train_svm, train_neural_network
from src.evaluate import evaluate_model

def main():
    print("Starting AMR Prediction Pipeline...")
    
    # 1. Load Data
    print("\n--- Phase 1: Loading Data ---")
    data_dir = "data/raw"
    try:
        amr_df, gene_df, pubchem_df = load_datasets(data_dir=data_dir)
        print(f"Loaded AMR data: {amr_df.shape}")
        print(f"Loaded Gene data: {gene_df.shape}")
        print(f"Loaded PubChem data: {pubchem_df.shape}")
    except FileNotFoundError as e:
        print(f"Error loading datasets: {e}")
        print(f"Please ensure the CSV files exist in the '{data_dir}' directory.")
        return

    # 2. Process Data
    print("\n--- Phase 2: Processing Data ---")
    processed_df = process_data(amr_df, gene_df, pubchem_df)
    print(f"Processed dataset shape: {processed_df.shape}")
    
    # Save the processed data
    processed_dir = "data/processed"
    os.makedirs(processed_dir, exist_ok=True)
    processed_path = os.path.join(processed_dir, "merged_data.csv")
    processed_df.to_csv(processed_path, index=False)
    print(f"Saved processed data to '{processed_path}'")
    
    # 3. Split and Scale
    print("\n--- Phase 3: Split & Scale ---")
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale(processed_df)
    print(f"Training features shape: {X_train_scaled.shape}")
    print(f"Testing features shape: {X_test_scaled.shape}")

    # 4. Model Training and Evaluation
    print("\n--- Phase 4: Model Training and Evaluation ---")
    
    # Random Forest
    rf_model = train_random_forest(X_train_scaled, y_train)
    evaluate_model(rf_model, X_test_scaled, y_test, model_name="Random Forest")
    
    # XGBoost
    xgb_model = train_xgboost(X_train_scaled, y_train)
    evaluate_model(xgb_model, X_test_scaled, y_test, model_name="XGBoost")
    
    # SVM
    svm_model = train_svm(X_train_scaled, y_train)
    evaluate_model(svm_model, X_test_scaled, y_test, model_name="Support Vector Machine")
    
    # TensorFlow Neural Network
    nn_model = train_neural_network(X_train_scaled, y_train)
    evaluate_model(nn_model, X_test_scaled, y_test, model_name="TensorFlow Neural Network")
    
    print("\nPipeline execution completed successfully!")

if __name__ == "__main__":
    main()
