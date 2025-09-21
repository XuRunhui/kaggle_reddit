#!/usr/bin/env python3
"""Evaluation utilities for Jigsaw competition."""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def split_training_data(data_path, test_size=0.2, random_state=42):
    """Split training data into train/validation sets."""
    train_df = pd.read_csv(f"{data_path}/train.csv")

    # Create stratified split by rule and subreddit
    train_df['rule_subreddit'] = train_df['rule'] + '_' + train_df['subreddit']

    train_data, val_data = train_test_split(
        train_df,
        test_size=test_size,
        random_state=random_state,
        stratify=train_df[['rule_violation', 'rule_subreddit']].apply(
            lambda x: f"{x['rule_violation']}_{x['rule_subreddit']}", axis=1
        )
    )

    # Remove helper column
    train_data = train_data.drop('rule_subreddit', axis=1)
    val_data = val_data.drop('rule_subreddit', axis=1)

    print(f"Training set: {len(train_data)} samples")
    print(f"Validation set: {len(val_data)} samples")
    print(f"Train violation rate: {train_data['rule_violation'].mean():.3f}")
    print(f"Val violation rate: {val_data['rule_violation'].mean():.3f}")

    return train_data, val_data

def calculate_column_averaged_auc(y_true, y_pred, rule_column):
    """Calculate column-averaged AUC as used in Kaggle competition."""
    unique_rules = rule_column.unique()
    aucs = []

    for rule in unique_rules:
        mask = rule_column == rule
        rule_y_true = y_true[mask]
        rule_y_pred = y_pred[mask]

        # Skip if only one class present
        if len(np.unique(rule_y_true)) < 2:
            print(f"Warning: Rule '{rule}' has only one class, skipping AUC calculation")
            continue

        try:
            auc = roc_auc_score(rule_y_true, rule_y_pred)
            aucs.append(auc)
            print(f"Rule '{rule}': AUC = {auc:.4f} (n={len(rule_y_true)})")
        except Exception as e:
            print(f"Error calculating AUC for rule '{rule}': {e}")

    if aucs:
        mean_auc = np.mean(aucs)
        print(f"\nColumn-averaged AUC: {mean_auc:.4f}")
        print(f"Individual AUCs: {aucs}")
        return mean_auc, aucs
    else:
        print("No valid AUCs calculated")
        return None, []

def evaluate_predictions(val_data, predictions, prediction_col='rule_violation'):
    """Evaluate predictions against validation data."""
    if len(val_data) != len(predictions):
        raise ValueError(f"Mismatch in lengths: val_data={len(val_data)}, predictions={len(predictions)}")

    y_true = val_data['rule_violation'].values
    y_pred = predictions[prediction_col].values
    rules = val_data['rule'].values

    return calculate_column_averaged_auc(y_true, y_pred, rules)

if __name__ == "__main__":
    from kaggle_reddit.src.constants import DATA_PATH

    # Split the data
    train_data, val_data = split_training_data(DATA_PATH)

    # Save splits
    train_data.to_csv("/workspace/kaggle_reddit/train_split.csv", index=False)
    val_data.to_csv("/workspace/kaggle_reddit/val_split.csv", index=False)
    print("\nSaved train_split.csv and val_split.csv")

    # Show rule distribution
    print("\nRule distribution in validation set:")
    print(val_data['rule'].value_counts())
    print("\nViolation rate by rule in validation set:")
    print(val_data.groupby('rule')['rule_violation'].agg(['count', 'mean']).round(3))