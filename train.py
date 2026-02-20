"""
Step 4: Train the multi-label email classifier.

Trains distilbert-base-multilingual-cased with a multi-label classification
head using BCEWithLogitsLoss. Optimized for 8GB VRAM (RTX PRO 2000).

Usage:
    python train.py

VRAM budget (~3-4 GB total):
    Model weights (fp16):     ~270 MB
    Optimizer states (AdamW):  ~540 MB
    Gradients:                 ~270 MB
    Batch (16 x 512 tokens):  ~500 MB
    Activations + overhead:    ~1-2 GB
"""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from prepare_dataset import LABEL_COLUMNS, load_email_dataset
from tokenize_dataset import tokenize_dataset

MODEL_NAME = "distilbert-base-multilingual-cased"
NUM_LABELS = len(LABEL_COLUMNS)


def compute_metrics(eval_pred):
    """Compute per-label and aggregate F1, precision, recall."""
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)

    results = {}

    # Per-label metrics
    for i, label_name in enumerate(LABEL_COLUMNS):
        results[f"{label_name}_f1"] = f1_score(
            labels[:, i], preds[:, i], zero_division=0
        )
        results[f"{label_name}_precision"] = precision_score(
            labels[:, i], preds[:, i], zero_division=0
        )
        results[f"{label_name}_recall"] = recall_score(
            labels[:, i], preds[:, i], zero_division=0
        )

    # Aggregate metrics
    results["macro_f1"] = f1_score(labels, preds, average="macro", zero_division=0)
    results["micro_f1"] = f1_score(labels, preds, average="micro", zero_division=0)
    results["sample_f1"] = f1_score(labels, preds, average="samples", zero_division=0)

    return results


def main():
    # Load and tokenize dataset
    dataset = load_email_dataset(
        "dataset/train.csv",
        "dataset/validation.csv",
        "dataset/test.csv",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenized = tokenize_dataset(dataset, tokenizer)

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
    )

    training_args = TrainingArguments(
        output_dir="./results/email-multilabel",
        # Epochs & batching
        num_train_epochs=5,
        per_device_train_batch_size=16,  # Fits comfortably in 8GB VRAM
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=1,
        # Learning rate
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        # Evaluation
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=3,
        # Performance (8GB VRAM)
        fp16=True,
        dataloader_num_workers=4,
        # Logging
        logging_steps=25,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Evaluate on test set
    results = trainer.evaluate(tokenized["test"])
    print("\nTest set results:")
    for key, value in sorted(results.items()):
        if "f1" in key or "precision" in key or "recall" in key:
            print(f"  {key}: {value:.3f}")

    # Save model and tokenizer
    trainer.save_model("./models/email-multilabel")
    tokenizer.save_pretrained("./models/email-multilabel")
    print("\nModel saved to ./models/email-multilabel")


if __name__ == "__main__":
    main()
