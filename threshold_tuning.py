"""
Step 5: Per-label threshold tuning.

Each label gets its own optimal decision threshold instead of using 0.5
for all labels. This is critical for multi-label classification where
label distributions vary.

Two strategies:
  A) Maximize F1 score
  B) Target a minimum precision (e.g., 90%)

Usage:
    python threshold_tuning.py

Requires a trained model in ./models/email-multilabel and test data.
"""

import json

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from prepare_dataset import LABEL_COLUMNS, load_email_dataset
from tokenize_dataset import tokenize_dataset

MODEL_NAME = "distilbert-base-multilingual-cased"
MODEL_PATH = "./models/email-multilabel"


def tune_thresholds(trainer, test_dataset, target_precision=0.90):
    """Find optimal per-label thresholds using precision-recall curves."""
    predictions = trainer.predict(test_dataset)
    logits = predictions.predictions
    labels = predictions.label_ids
    probs = 1 / (1 + np.exp(-logits))

    best_thresholds = {}

    for i, label_name in enumerate(LABEL_COLUMNS):
        precisions, recalls, thresholds = precision_recall_curve(
            labels[:, i], probs[:, i]
        )

        # Strategy A: Maximize F1
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = np.argmax(f1_scores[:-1])
        best_threshold_f1 = thresholds[best_idx]

        # Strategy B: Target precision
        valid = precisions[:-1] >= target_precision
        if valid.any():
            best_idx_prec = np.where(valid)[0][np.argmax(recalls[:-1][valid])]
            best_threshold_prec = thresholds[best_idx_prec]
        else:
            best_threshold_prec = 0.5

        # Default to Strategy A (max F1)
        best_thresholds[label_name] = float(best_threshold_f1)

        preds_tuned = (probs[:, i] >= best_thresholds[label_name]).astype(int)
        f1 = f1_score(labels[:, i], preds_tuned, zero_division=0)

        print(f"{label_name}:")
        print(f"  Best threshold (max F1): {best_threshold_f1:.3f}")
        print(f"  Best threshold (P>={int(target_precision*100)}%):  {best_threshold_prec:.3f}")
        print(f"  F1 at chosen threshold:  {f1:.3f}")
        print()

    return best_thresholds


def main():
    # Load test data
    dataset = load_email_dataset(
        "dataset/train.csv",
        "dataset/validation.csv",
        "dataset/test.csv",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    tokenized = tokenize_dataset(dataset, tokenizer)

    # Load trained model
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    trainer = Trainer(model=model)

    # Tune thresholds
    best_thresholds = tune_thresholds(trainer, tokenized["test"])

    # Save thresholds
    output_path = f"{MODEL_PATH}/thresholds.json"
    with open(output_path, "w") as f:
        json.dump(best_thresholds, f, indent=2)

    print(f"Saved thresholds to {output_path}: {best_thresholds}")


if __name__ == "__main__":
    main()
