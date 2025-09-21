# Project paths
PROJECT_ROOT = "/workspace/kaggle_reddit"
DATA_PATH = f"{PROJECT_ROOT}/jigsaw-agile-community-rules"
OUTPUT_PATH = f"{PROJECT_ROOT}/data"

# Model paths
BASE_MODEL_PATH = "/data/models/qwen2.5-0.5b-instruct"
LORA_PATH = "/data/lora/qwen2.5-0.5b/"

# For 14B model inference (AWQ quantized)
MODEL_14B_PATH = "/data/models/qwen2.5-14b-instruct-awq"
LORA_14B_PATH = "/data/lora/qwen2.5-14b/"

# For embedding model
EMBEDDING_MODEL_PATH = "/data/models/qwen3-embedding-0.6b"
EMBEDDING_OUTPUT_PATH = "/data/embeddings/qwen3-finetuned/"

# Environment
PYTHON_BIN = "/data/venv/jigsaw/bin/python3"

POSITIVE_ANSWER = "Yes"
NEGATIVE_ANSWER = "No"
COMPLETE_PHRASE = "Answer:"
BASE_PROMPT = '''You are given a comment from reddit and a rule. Your task is to classify whether the comment violates the rule. Only respond Yes/No.'''

# https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/main/config_sentence_transformers.json
EMBEDDING_MODEL_QUERY = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

CLEAN_TEXT = True
TOP_K = 2000
BATCH_SIZE = 128