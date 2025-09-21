#!/usr/bin/env python3
"""Test basic functionality of the notebook components."""

import sys
sys.path.append('/workspace/kaggle_reddit')

import pandas as pd
from kaggle_reddit.src.constants import DATA_PATH, BASE_MODEL_PATH
from utils import get_dataframe_to_train, build_dataset

def test_data_processing():
    """Test data processing functions."""
    print("Testing data processing...")

    try:
        # Test data loading and processing
        dataframe = get_dataframe_to_train(DATA_PATH)
        print(f"✓ Processed dataframe: {len(dataframe)} samples")
        print(f"  - Columns: {list(dataframe.columns)}")
        print(f"  - Violation rate: {dataframe['rule_violation'].mean():.3f}")

        # Test dataset building
        dataset = build_dataset(dataframe.head(10))  # Test with small sample
        print(f"✓ Built dataset: {len(dataset)} samples")
        print(f"  - Features: {dataset.features}")

        # Show example prompt
        sample_prompt = dataset[0]['prompt']
        print(f"\nExample prompt (first 300 chars):\n{sample_prompt[:300]}...")

        return True

    except Exception as e:
        print(f"✗ Error in data processing: {e}")
        return False

def test_model_paths():
    """Test model paths exist."""
    print("\nTesting model paths...")

    import os

    paths_to_check = [
        (BASE_MODEL_PATH, "Base model"),
        (f"{BASE_MODEL_PATH}/config.json", "Model config"),
        (f"{BASE_MODEL_PATH}/tokenizer.json", "Tokenizer")
    ]

    all_good = True
    for path, name in paths_to_check:
        if os.path.exists(path):
            print(f"✓ {name}: {path}")
        else:
            print(f"✗ {name} missing: {path}")
            all_good = False

    return all_good

if __name__ == "__main__":
    print("=== Basic Functionality Test ===")

    data_ok = test_data_processing()
    paths_ok = test_model_paths()

    print(f"\n=== Results ===")
    print(f"Data processing: {'✓' if data_ok else '✗'}")
    print(f"Model paths: {'✓' if paths_ok else '✗'}")

    if data_ok and paths_ok:
        print("\n🎉 Basic tests passed!")
    else:
        print("\n❌ Some tests failed.")