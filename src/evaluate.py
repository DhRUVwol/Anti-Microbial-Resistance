import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

def evaluate_model(model, X_test, y_test, model_name="Model"):
    print(f"--- Evaluating {model_name} ---")
    
    # For TensorFlow model, the prediction format might be different
    if "TensorFlow" in model_name:
        y_pred_prob = model.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    else:
        y_pred = model.predict(X_test)
        
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot and save confusion matrix for Random Forest
    if model_name == "Random Forest":
        print("Generating confusion matrix heatmap for Random Forest...")
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Susceptible (0)', 'Resistant (1)'], yticklabels=['Susceptible (0)', 'Resistant (1)'])
        plt.title('Confusion Matrix - Random Forest')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        # Ensure the evaluation directory exists or save to current directory
        save_path = "rf_confusion_matrix.png"
        plt.savefig(save_path)
        print(f"Confusion matrix saved to {save_path}")
        plt.close()
