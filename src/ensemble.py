import pandas as pd
import numpy as np

def create_ensemble():
    """Create ensemble from multiple model predictions."""

    # Load predictions from different models
    try:
        q = pd.read_csv('/workspace/kaggle_reddit/submission_qwen.csv')
        print("✓ Loaded Qwen 0.5B predictions")
    except FileNotFoundError:
        print("✗ submission_qwen.csv not found")
        return None

    try:
        l = pd.read_csv('/workspace/kaggle_reddit/submission_qwen3.csv')
        print("✓ Loaded Qwen3 embedding predictions")
    except FileNotFoundError:
        print("✗ submission_qwen3.csv not found")
        # Create dummy predictions with same row_ids
        l = q.copy()
        l['rule_violation'] = 0.5
        print("Using dummy embedding predictions")

    try:
        m = pd.read_csv('/workspace/kaggle_reddit/submission_qwen14b.csv')
        print("✓ Loaded Qwen 14B predictions")
    except FileNotFoundError:
        print("✗ submission_qwen14b.csv not found")
        # Create dummy predictions with same row_ids
        m = q.copy()
        m['rule_violation'] = 0.5
        print("Using dummy 14B predictions")

    # Rank-based ensemble as in original notebook
    rq = q['rule_violation'].rank(method='average') / (len(q)+1)
    rl = l['rule_violation'].rank(method='average') / (len(l)+1)
    rm = m['rule_violation'].rank(method='average') / (len(m)+1)

    # Weighted ensemble (you can tune these weights)
    blend = 0.5*rq + 0.3*rl + 0.2*rm

    # Create final submission
    final_submission = q[['row_id']].copy()
    final_submission['rule_violation'] = blend

    final_submission.to_csv('/workspace/kaggle_reddit/submission_final.csv', index=False)
    print("✓ Saved final ensemble submission")

    return final_submission

if __name__ == "__main__":
    print("Creating ensemble submission...")
    result = create_ensemble()
    if result is not None:
        print(f"Final submission shape: {result.shape}")
        print(f"Rule violation range: {result['rule_violation'].min():.4f} - {result['rule_violation'].max():.4f}")
        print(result.head())