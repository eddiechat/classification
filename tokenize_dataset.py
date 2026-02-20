"""
Step 2: Tokenize the prepared dataset.

Tokenizes email text using the DistilBERT multilingual tokenizer and
prepares the dataset for training with proper label formatting.

Usage:
    python tokenize_dataset.py
"""

from transformers import AutoTokenizer

from prepare_dataset import LABEL_COLUMNS, load_email_dataset

MODEL_NAME = "distilbert-base-multilingual-cased"
MAX_LENGTH = 512


def tokenize_dataset(dataset, tokenizer, max_length=MAX_LENGTH):
    """Tokenize all splits and set format to torch tensors."""

    def tokenize_fn(batch):
        tokens = tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        tokens["labels"] = [list(map(float, lbl)) for lbl in batch["labels"]]
        return tokens

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    tokenized.set_format("torch")
    return tokenized


if __name__ == "__main__":
    dataset = load_email_dataset(
        "dataset/train.csv",
        "dataset/validation.csv",
        "dataset/test.csv",
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenized = tokenize_dataset(dataset, tokenizer)
    print(tokenized)
    print(f"\nLabel columns: {LABEL_COLUMNS}")
    print(f"Sample labels shape: {tokenized['train'][0]['labels'].shape}")
