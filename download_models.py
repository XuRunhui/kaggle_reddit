#!/usr/bin/env python3
"""Download models for Jigsaw competition."""

import os
import sys
sys.path.insert(0, '/workspace/venv/jigsaw/lib/python3.10/site-packages')

from huggingface_hub import snapshot_download

def download_model(repo_id, local_dir):
    """Download a model from HuggingFace Hub."""
    print(f"Downloading {repo_id} to {local_dir}")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            local_dir_use_symlinks=False
        )
        print(f"✓ Successfully downloaded {repo_id}")
    except Exception as e:
        print(f"✗ Failed to download {repo_id}: {e}")

if __name__ == "__main__":
    models = [
        ("Qwen/Qwen2.5-0.5B-Instruct", "/data/models/qwen2.5-0.5b-instruct"),
        ("Qwen/Qwen2.5-14B-Instruct-AWQ", "/data/models/qwen2.5-14b-instruct-awq"),
        ("Qwen/Qwen3-Embedding-0.6B", "/data/models/qwen3-embedding-0.6b")
    ]

    for repo_id, local_dir in models:
        os.makedirs(local_dir, exist_ok=True)
        download_model(repo_id, local_dir)