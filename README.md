# Multi-Label Email Classification

Finetune `distilbert-base-multilingual-cased` for multi-label email classification. A single model with independent sigmoid heads classifies emails across multiple dimensions simultaneously.

## Labels

| Label | Description |
|---|---|
| `important` | Requires personal attention; real consequences if ignored |
| `actionable` | Recipient needs to do something (reply, approve, decide) |
| `time_sensitive` | Has a deadline or expires soon |
| `financial` | Invoices, payments, tax, fraud alerts |
| `automated` | Machine-generated, no human sender |

## Setup

```bash
python -m venv email-classifier
# Windows: .\email-classifier\Scripts\activate
# Linux/Mac: source email-classifier/bin/activate

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Dataset

Place your CSV files in `dataset/`:

```
dataset/
  train.csv
  validation.csv
  test.csv
```

CSV format — each label is a separate column:

```csv
text,important,actionable,time_sensitive,financial,automated
"[FROM: John Smith <john@company.com>]...",1,1,1,0,0
```

Use `format_email_input.py` to assemble the `text` field from email metadata.

## Pipeline

Run scripts in order:

| Step | Script | Description |
|---|---|---|
| 1 | `prepare_dataset.py` | Load CSVs, check label balance |
| 2 | `tokenize_dataset.py` | Tokenize with DistilBERT tokenizer |
| 3 | `train.py` | Train the model (uses `model.py`) |
| 4 | `threshold_tuning.py` | Find optimal per-label thresholds |
| 5 | `evaluate.py` | Classification reports + error analysis |
| 6 | `export_onnx.py` | Export to ONNX format |
| 7 | `quantize.py` | Quantize to INT8 (~65 MB) |
| 8 | `verify_onnx.py` | Verify quantized model |

## Utilities

- `model.py` — Model definitions (custom head + simple built-in approach)
- `format_email_input.py` — Assemble email metadata + body into model input text

## Output

The final quantized model is saved to `models/email-multilabel-quantized/` containing:

```
model_quantized.onnx    (~65 MB)
tokenizer.json
tokenizer_config.json
special_tokens_map.json
vocab.txt
thresholds.json
```
