"""
Step 9: Verify the quantized ONNX model.

Runs inference on sample emails using the quantized model and
per-label thresholds to confirm everything works end-to-end.

Usage:
    python verify_onnx.py
"""

import json

import numpy as np
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

QUANTIZED_PATH = "./models/email-multilabel-quantized"


def main():
    tokenizer = AutoTokenizer.from_pretrained(QUANTIZED_PATH)
    model = ORTModelForSequenceClassification.from_pretrained(QUANTIZED_PATH)

    with open(f"{QUANTIZED_PATH}/thresholds.json") as f:
        thresholds = json.load(f)

    label_names = list(thresholds.keys())

    test_emails = [
        (
            "[FROM: Jane <jane@work.com>]\n"
            "[TO: 1 recipients]\n"
            "[LIST_UNSUBSCRIBE: absent]\n"
            "Subject: Need your approval by EOD\n\n"
            "Hi, the contract needs your sign-off before 5pm today."
        ),
        (
            "[FROM: no-reply@store.com]\n"
            "[TO: 50000 recipients]\n"
            "[LIST_UNSUBSCRIBE: present]\n"
            "Subject: 50% off everything this weekend!\n\n"
            "Don't miss our biggest sale of the year."
        ),
    ]

    for email_text in test_emails:
        inputs = tokenizer(
            email_text, return_tensors="pt", truncation=True, max_length=512
        )
        outputs = model(**inputs)
        logits = outputs.logits.detach().numpy()[0]
        probs = 1 / (1 + np.exp(-logits))

        print(f"\nEmail: {email_text[:80]}...")
        for i, label in enumerate(label_names):
            t = thresholds[label]
            verdict = "YES" if probs[i] >= t else "NO"
            print(f"  {label}: {verdict} (prob={probs[i]:.3f}, threshold={t:.3f})")


if __name__ == "__main__":
    main()
