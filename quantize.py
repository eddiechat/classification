"""
Step 8: Quantize the ONNX model to INT8.

Applies dynamic quantization (AVX-512 VNNI) to reduce model size
from ~260MB to ~65MB while maintaining classification quality.

Usage:
    python quantize.py
"""

import shutil

from optimum.onnxruntime import ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig

ONNX_PATH = "./models/email-multilabel-onnx"
QUANTIZED_PATH = "./models/email-multilabel-quantized"


def main():
    quantizer = ORTQuantizer.from_pretrained(ONNX_PATH)
    qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False)

    quantizer.quantize(
        save_dir=QUANTIZED_PATH,
        quantization_config=qconfig,
    )

    # Copy thresholds to quantized dir
    shutil.copy(
        f"{ONNX_PATH}/thresholds.json",
        f"{QUANTIZED_PATH}/thresholds.json",
    )

    print(f"Quantized model saved to {QUANTIZED_PATH}")


if __name__ == "__main__":
    main()
