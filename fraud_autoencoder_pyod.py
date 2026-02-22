#!/usr/bin/env python3
"""
Hands-On Assignment 4 (MSCS-633): Unsupervised Deep Learning Fraud Detection with PyOD AutoEncoder

This script trains an AutoEncoder (PyOD) on the Kaggle credit card fraud dataset (creditcard.csv),
then flags anomalies using reconstruction error.

Dataset expected (Kaggle):
- creditcard.csv
- Column 'Class' is 1 for fraud, 0 for normal

How to run:
  python3 fraud_autoencoder_pyod.py --data creditcard.csv --contamination 0.0017

Notes:
- This is UNSUPERVISED training: labels are only used for evaluation.
- For reproducibility, we set random_state where supported.
"""

import argparse
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score

from pyod.models.auto_encoder import AutoEncoder


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="creditcard.csv", help="Path to Kaggle creditcard.csv")
    p.add_argument("--contamination", type=float, default=0.0017,
                   help="Expected outlier fraction (fraud rate ~0.172% in Kaggle dataset)")
    p.add_argument("--test_size", type=float, default=0.3)
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--epoch_num", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(
            f"Dataset not found at: {args.data}\n"
            f"Download from Kaggle (Credit Card Fraud Detection) and place creditcard.csv next to this script "
            f"or pass --data /path/to/creditcard.csv"
        )

    df = pd.read_csv(args.data)

    if "Class" not in df.columns:
        raise ValueError("Expected column 'Class' in dataset (0=normal, 1=fraud).")

    # Features and labels (labels are for evaluation only)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int).values

    # Train/test split (stratify to preserve fraud ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    # Standardize features (important for AE)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Build AutoEncoder
    # Hidden layers are a common, simple choice; you can tune these.
    clf = AutoEncoder(
    hidden_neuron_list=[64, 32],
    hidden_activation_name="relu",
    batch_norm=True,
    dropout_rate=0.2,
    epoch_num=args.epoch_num,
    batch_size=args.batch_size,
    contamination=args.contamination,
    random_state=args.random_state,
    verbose=1
    )

    # Train (unsupervised)
    clf.fit(X_train_scaled)

    # Predict: 0=inlier, 1=outlier
    y_pred = clf.predict(X_test_scaled)

    # Decision scores: higher means more abnormal (reconstruction error)
    scores = clf.decision_function(X_test_scaled)

    # Metrics
    print("\n=== Confusion Matrix (rows=true, cols=pred) ===")
    print(confusion_matrix(y_test, y_pred))

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=4))

    # AUC/PR-AUC using scores
    try:
        roc = roc_auc_score(y_test, scores)
        ap = average_precision_score(y_test, scores)
        print(f"ROC-AUC: {roc:.6f}")
        print(f"PR-AUC : {ap:.6f}")
    except Exception as e:
        print("Could not compute ROC-AUC / PR-AUC:", e)

    # Show top suspicious transactions (indices in test set)
    top_k = 10
    top_idx = np.argsort(scores)[-top_k:][::-1]
    print(f"\n=== Top {top_k} suspicious transactions in TEST set (highest anomaly scores) ===")
    for rank, i in enumerate(top_idx, start=1):
        print(f"{rank:>2}. test_index={i:>6}  score={scores[i]:.6f}  true_label={y_test[i]}")

if __name__ == "__main__":
    main()
