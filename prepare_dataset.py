"""
Step 1: Prepare the email classification dataset.

Loads train/validation/test CSV files and converts them into a HuggingFace
DatasetDict suitable for multi-label classification training.

CSV format:
    text,important,actionable,time_sensitive,financial,automated
    "[FROM: ...]...",1,0,1,0,0

Usage:
    python prepare_dataset.py
"""

import pandas as pd
from datasets import Dataset, DatasetDict

LABEL_COLUMNS = ["important", "actionable", "time_sensitive", "financial", "automated"]


def load_email_dataset(
    train_path: str,
    val_path: str,
    test_path: str,
) -> DatasetDict:
    """Load CSV files and pack label columns into a single list column."""
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    for df in [train_df, val_df, test_df]:
        df["labels"] = df[LABEL_COLUMNS].values.tolist()

    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_df[["text", "labels"]]),
            "validation": Dataset.from_pandas(val_df[["text", "labels"]]),
            "test": Dataset.from_pandas(test_df[["text", "labels"]]),
        }
    )


if __name__ == "__main__":
    dataset = load_email_dataset(
        "dataset/train.csv",
        "dataset/validation.csv",
        "dataset/test.csv",
    )
    print(dataset)

    # Check per-label positive rates
    train_df = pd.read_csv("dataset/train.csv")
    for col in LABEL_COLUMNS:
        pos_rate = train_df[col].mean()
        print(f"  {col}: {pos_rate:.1%} positive ({train_df[col].sum()}/{len(train_df)})")
