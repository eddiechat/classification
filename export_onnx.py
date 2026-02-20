"""
Step 7: Export the trained model to ONNX format.

Converts the PyTorch model to ONNX using Hugging Face Optimum,
and copies the tokenizer and thresholds to the output directory.

Usage:
    python export_onnx.py
"""

import shutil

from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

MODEL_PATH = "./models/email-multilabel"
ONNX_PATH = "./models/email-multilabel-onnx"


def main():
    # Export to ONNX
    ort_model = ORTModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        export=True,
    )
    ort_model.save_pretrained(ONNX_PATH)

    # Copy tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    tokenizer.save_pretrained(ONNX_PATH)

    # Copy thresholds
    shutil.copy(
        f"{MODEL_PATH}/thresholds.json",
        f"{ONNX_PATH}/thresholds.json",
    )

    print(f"ONNX model saved to {ONNX_PATH}")


if __name__ == "__main__":
    main()
