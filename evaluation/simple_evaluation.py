#!/usr/bin/env python3
"""Simple evaluation utilities."""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

def split_training_data(data_path, test_size=0.2, random_state=42):
    """Split training data into train/validation sets."""
    train_df = pd.read_csv(f"{data_path}/train.csv")

    # Simple random split by rule to ensure balanced distribution
    np.random.seed(random_state)

    train_list = []
    val_list = []

    for rule in train_df['rule'].unique():
        rule_data = train_df[train_df['rule'] == rule].copy()
        n_val = max(1, int(len(rule_data) * test_size))  # Ensure at least 1 validation sample

        # Random indices for validation
        val_indices = np.random.choice(len(rule_data), n_val, replace=False)
        val_mask = np.zeros(len(rule_data), dtype=bool)
        val_mask[val_indices] = True

        val_list.append(rule_data[val_mask])
        train_list.append(rule_data[~val_mask])

    train_data = pd.concat(train_list, ignore_index=True)
    val_data = pd.concat(val_list, ignore_index=True)

    print(f"Training set: {len(train_data)} samples")
    print(f"Validation set: {len(val_data)} samples")
    print(f"Train violation rate: {train_data['rule_violation'].mean():.3f}")
    print(f"Val violation rate: {val_data['rule_violation'].mean():.3f}")

    return train_data, val_data

def calculate_column_averaged_auc(y_true, y_pred, rule_column):
    """Calculate column-averaged AUC."""
    import pandas as pd
    rule_series = pd.Series(rule_column)
    unique_rules = rule_series.unique()
    aucs = []

    for rule in unique_rules:
        mask = rule_series == rule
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
    import sys
    sys.path.append('/workspace/kaggle_reddit')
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