"""
Step 6: Evaluate the trained model and perform error analysis.

Applies per-label thresholds from threshold_tuning.py, prints detailed
classification reports, and identifies suspicious cross-label predictions
(e.g., actionable but not important).

Usage:
    python evaluate.py
"""

import json

import numpy as np
from sklearn.metrics import classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from prepare_dataset import LABEL_COLUMNS, load_email_dataset
from tokenize_dataset import tokenize_dataset

MODEL_PATH = "./models/email-multilabel"


def main():
    # Load test data
    dataset = load_email_dataset(
        "dataset/train.csv",
        "dataset/validation.csv",
        "dataset/test.csv",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    tokenized = tokenize_dataset(dataset, tokenizer)

    # Load model and predict
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    trainer = Trainer(model=model)

    predictions = trainer.predict(tokenized["test"])
    logits = predictions.predictions
    labels = predictions.label_ids
    probs = 1 / (1 + np.exp(-logits))

    # Load per-label thresholds
    with open(f"{MODEL_PATH}/thresholds.json") as f:
        thresholds = json.load(f)

    # Per-label classification reports
    for i, label_name in enumerate(LABEL_COLUMNS):
        t = thresholds[label_name]
        preds = (probs[:, i] >= t).astype(int)
        print(f"\n{'='*50}")
        print(f"  {label_name} (threshold={t:.3f})")
        print(f"{'='*50}")
        print(
            classification_report(
                labels[:, i],
                preds,
                target_names=["NO", "YES"],
                zero_division=0,
            )
        )

    # Cross-label error analysis
    preds_all = np.array(
        [
            (probs[:, i] >= thresholds[name]).astype(int)
            for i, name in enumerate(LABEL_COLUMNS)
        ]
    ).T

    actionable_idx = LABEL_COLUMNS.index("actionable")
    important_idx = LABEL_COLUMNS.index("important")

    odd_cases = np.where(
        (preds_all[:, actionable_idx] == 1) & (preds_all[:, important_idx] == 0)
    )[0]
    print(
        f"\n{len(odd_cases)} emails predicted as actionable but NOT important"
        " -- review these"
    )


if __name__ == "__main__":
    main()
