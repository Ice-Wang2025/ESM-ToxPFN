import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from tabpfn import TabPFNClassifier

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Path to the directory for TabPFN checkpoints (weights)
# This path allows offline usage if the weights are already downloaded there.
TABPFN_BASE_PATH = os.path.join(os.getcwd(), 'tabpfn_models')

# Input Data Path (Update this to your target dataset)
DATA_FILE_PATH = r"input_data.xlsx"

# Output Directory
OUTPUT_DIR = r"TabPFN_Results"

# Model Parameters
N_ENSEMBLE_CONFIGURATIONS = 32
DEVICE = 'cpu'

# -----------------------------------------------------------------------------
# Evaluator Class
# -----------------------------------------------------------------------------

class TabPFNEvaluator:
    def __init__(self, base_path=TABPFN_BASE_PATH, device=DEVICE):
        self.base_path = base_path
        self.device = device
        
        # Ensure output directory exists
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
            
        # Suppress warnings for cleaner logs
        warnings.filterwarnings("ignore")

    def load_data(self, file_path):
        """
        Loads dataset from CSV or Excel.
        Assumes the last column is the target label.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")
            
        print(f"[INFO] Loading data from: {file_path}")
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file_path)
        else:
            raise ValueError("Unsupported file format. Please use .csv or .xlsx")
            
        # Separate features and target
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        
        # Ensure binary classification
        unique_classes = np.unique(y)
        if len(unique_classes) != 2:
            print(f"[WARNING] Dataset classes: {unique_classes}. Expected binary classification.")
            
        print(f"[INFO] Dataset shape: {df.shape}")
        return X, y

    def calculate_metrics(self, y_true, y_pred, y_prob):
        """
        Computes 8 key classification metrics.
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Specificity calculation
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "Specificity": specificity,
            "F1 Score": f1_score(y_true, y_pred, zero_division=0),
            "MCC": matthews_corrcoef(y_true, y_pred),
            "ROC AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
            "PR AUC": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0
        }

    def run_kfold_evaluation(self, file_path, n_splits=5):
        """
        Runs Stratified K-Fold Cross-Validation with Standard Scaling and TabPFN.
        """
        X, y = self.load_data(file_path)
        
        # Random State is None to ensure randomness (no fixed seed)
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=None)
        
        print(f"[INFO] Starting {n_splits}-Fold Cross-Validation (Random Seed Disabled)...")
        
        fold_metrics = []
        
        for fold, (train_index, test_index) in enumerate(kf.split(X, y)):
            fold_start_time = time.time()
            
            X_train, X_test = X[train_index], X[test_index]
            y_train, y_test = y[train_index], y[test_index]
            
            # Preprocessing: Validating on test set using scaler fitted on training set
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Initialize TabPFN
            classifier = TabPFNClassifier(
                device=self.device,
                N_ensemble_configurations=N_ENSEMBLE_CONFIGURATIONS,
                base_path=self.base_path
            )
            
            # Train
            classifier.fit(X_train_scaled, y_train)
            
            # Predict
            y_pred = classifier.predict(X_test_scaled)
            y_prob = classifier.predict_proba(X_test_scaled)[:, 1]
            
            # Metrics
            metrics = self.calculate_metrics(y_test, y_pred, y_prob)
            metrics['Fold'] = fold + 1
            metrics['Training Time (s)'] = round(time.time() - fold_start_time, 2)
            
            fold_metrics.append(metrics)
            print(f"  [Fold {fold+1}] Accuracy: {metrics['Accuracy']:.4f}, AUC: {metrics['ROC AUC']:.4f}")
            
        # Aggregate Results
        results_df = pd.DataFrame(fold_metrics)
        
        # Calculate Mean and Std
        mean_row = results_df.mean(numeric_only=True)
        std_row = results_df.std(numeric_only=True)
        
        mean_row['Fold'] = 'Mean'
        std_row['Fold'] = 'Std'
        
        final_df = pd.concat([results_df, pd.DataFrame([mean_row]), pd.DataFrame([std_row])], ignore_index=True)
        
        # Save Results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_filename = f"TabPFN_Evaluation_{timestamp}.csv"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        final_df.to_csv(output_path, index=False)
        print(f"\n[INFO] Evaluation complete. Results saved to: {output_path}")
        print("-" * 80)
        print(final_df[['Fold', 'Accuracy', 'ROC AUC', 'PR AUC', 'F1 Score', 'Specificity']].to_string(index=False))
        print("-" * 80)

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print("=========================================")
    print("      TabPFN Evaluation Script           ")
    print("=========================================")
    
    # Check if data file exists before running
    if os.path.exists(DATA_FILE_PATH):
        evaluator = TabPFNEvaluator()
        evaluator.run_kfold_evaluation(DATA_FILE_PATH, n_splits=5)
    else:
        print(f"[ERROR] Data file not found at: {DATA_FILE_PATH}")
        print("Please edit 'DATA_FILE_PATH' in the Configuration section at the top of this script.")
