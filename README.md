# [ESM-ToxPFN: A Robust Framework for Hemolytic-Toxicity  Prediction via Fusion of ESM2 Embeddings and Tabular Prior-Data Fitted Networks]

This repository provides the code and supporting resources for ESM-ToxPFN, a hemolytic-toxicity prediction framework that integrates ESM2-650M sequence embeddings with handcrafted physicochemical/compositional features, followed by LASSO-based feature selection and a TabPFN-based classifier. The workflow constructs handcrafted, ESM2, and fused feature tables, applies a stratified 8:2 split into training and independent test sets, and performs all data-driven steps (including standardization fitting, LASSO selection, hyperparameter search, and model training) on the training set only to reduce leakage risk. The repository is intended to support reproduction of the model-training pipeline and independent test-set evaluation reported in the manuscript.

## Usage

1. **Environment Setup**
    The Python environment and dependencies are listed in `requirements.txt`. Install them using:


2. **Data Preparation**
    - Place your dataset (Excel `.xlsx` or CSV `.csv`) in the project directory.
    - Ensure the label/target is in the **last column**.

      The results will be saved in the `TabPFN_Results/` directory.

## Requirements

numpy==1.26.4
pandas==2.3.3
scikit-learn==1.7.2
tabpfn==0.1.10
openpyxl==3.1.5
torch>=2.2.0
