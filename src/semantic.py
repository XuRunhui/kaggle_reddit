import pandas as pd
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import semantic_search, dot_score
from tqdm.auto import tqdm
from peft import PeftModel, PeftConfig

# Updated imports to use local constants
from constants import DATA_PATH, EMBEDDING_MODEL_PATH, EMBEDDING_MODEL_QUERY, TOP_K, BATCH_SIZE, EMBEDDING_OUTPUT_PATH


def build_prompt(row):
    return f"""r/{row["subreddit"]}\nComment: {row["body"]}"""


def cleaner(text):
    try:
        from cleantext import clean
        return clean(
            text,
            fix_unicode=True,
            to_ascii=True,
            lower=False,
            no_line_breaks=False,
            no_urls=True,
            no_emails=True,
            no_phone_numbers=True,
            no_numbers=False,
            no_digits=False,
            no_currency_symbols=False,
            no_punct=False,
            replace_with_url="<URL>",
            replace_with_email="<EMAIL>",
            replace_with_phone_number="<PHONE>",
            lang="en",
        )
    except ImportError:
        print("cleantext not available, returning original text")
        return text


def get_dataframe_to_train(data_path):
    train_dataset = pd.read_csv(f"{data_path}/train.csv")
    test_dataset = pd.read_csv(f"{data_path}/test.csv").sample(frac=0.6, random_state=42).reset_index(drop=True)

    flatten = []
    flatten.append(train_dataset[["body", "rule", "subreddit", "rule_violation"]])

    for violation_type in ["positive", "negative"]:
        for i in range(1, 3):
            sub_dataset = test_dataset[[f"{violation_type}_example_{i}", "rule", "subreddit"]].copy()
            sub_dataset = sub_dataset.rename(columns={f"{violation_type}_example_{i}": "body"})
            sub_dataset["rule_violation"] = 1 if violation_type == "positive" else 0
            flatten.append(sub_dataset)

    dataframe = pd.concat(flatten, axis=0)
    dataframe = dataframe.drop_duplicates(ignore_index=True)
    return dataframe


def prepare_dataframe(dataframe):
    dataframe["prompt"] = dataframe.apply(build_prompt, axis=1)

    # Clean text if cleantext is available
    try:
        tqdm.pandas(desc="cleaner")
        dataframe["prompt"] = dataframe["prompt"].progress_apply(cleaner)
    except:
        print("Skipping text cleaning")

    if "rule_violation" in dataframe.columns:
        dataframe["rule_violation"] = dataframe["rule_violation"].map(
            {
                1: 1,
                0: -1,
            }
        )

    return dataframe


def get_scores(test_dataframe):
    corpus_dataframe = get_dataframe_to_train(DATA_PATH)
    corpus_dataframe = prepare_dataframe(corpus_dataframe)

    # Check if we have a fine-tuned embedding model, otherwise use base model
    if os.path.exists(EMBEDDING_OUTPUT_PATH):
        print(f"Loading fine-tuned embedding model from {EMBEDDING_OUTPUT_PATH}")
        # Load base model
        model = AutoModelForCausalLM.from_pretrained(EMBEDDING_MODEL_PATH)
        tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_PATH)

        # Load adapter configuration and model
        adapter_config = PeftConfig.from_pretrained(EMBEDDING_OUTPUT_PATH)
        lora_model = PeftModel.from_pretrained(model, EMBEDDING_OUTPUT_PATH, config=adapter_config)
        merged_model = lora_model.merge_and_unload()
        tokenizer.save_pretrained("/workspace/kaggle_reddit/Qwen3Emb_Finetuned")
        merged_model.save_pretrained("/workspace/kaggle_reddit/Qwen3Emb_Finetuned")

        # Create SentenceTransformer from merged encoder
        embedding_model = SentenceTransformer(model_name_or_path="/workspace/kaggle_reddit/Qwen3Emb_Finetuned", device="cuda")
    else:
        print(f"Using base embedding model from {EMBEDDING_MODEL_PATH}")
        # Use base model directly
        embedding_model = SentenceTransformer(model_name_or_path=EMBEDDING_MODEL_PATH, device="cuda")

    print('Done loading model!')

    result = []
    for rule in tqdm(test_dataframe["rule"].unique(), desc=f"Generate scores for each rule"):
        test_dataframe_part = test_dataframe.query("rule == @rule").reset_index(drop=True)
        corpus_dataframe_part = corpus_dataframe.query("rule == @rule").reset_index(drop=True)
        corpus_dataframe_part = corpus_dataframe_part.reset_index(names="row_id")

        query_embeddings = embedding_model.encode(
            sentences=test_dataframe_part["prompt"].tolist(),
            prompt=EMBEDDING_MODEL_QUERY,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_tensor=True,
            device="cuda",
            normalize_embeddings=True,
        )
        document_embeddings = embedding_model.encode(
            sentences=corpus_dataframe_part["prompt"].tolist(),
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_tensor=True,
            device="cuda",
            normalize_embeddings=True,
        )
        test_dataframe_part["semantic"] = semantic_search(
            query_embeddings,
            document_embeddings,
            top_k=TOP_K,
            score_function=dot_score,
        )
        def get_score(semantic):
            semantic = pd.DataFrame(semantic)
            semantic = semantic.merge(
                corpus_dataframe_part[["row_id", "rule_violation"]],
                how="left",
                left_on="corpus_id",
                right_on="row_id",
            )
            semantic["score"] = semantic["score"]*semantic["rule_violation"]
            raw_score = semantic["score"].sum()
            # Normalize to 0-1 using sigmoid function
            import math
            return 1 / (1 + math.exp(-raw_score))

        tqdm.pandas(desc=f"Add label for {rule=}")
        test_dataframe_part["rule_violation"] = test_dataframe_part["semantic"].progress_apply(get_score)
        result.append(test_dataframe_part[["row_id", "rule_violation"]].copy())

    submission = pd.concat(result, axis=0)
    return submission


def generate_submission():
    test_dataframe = pd.read_csv(f"{DATA_PATH}/test.csv")
    test_dataframe = prepare_dataframe(test_dataframe)

    submission = get_scores(test_dataframe)
    submission = test_dataframe[["row_id"]].merge(submission, on="row_id", how="left")
    submission.to_csv("/workspace/kaggle_reddit/data/submission_qwen3.csv", index=False)
    print("Saved submission_qwen3.csv")


if __name__ == "__main__":
    import os
    generate_submission()