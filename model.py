"""
Step 3: Multi-label email classifier model definitions.

Provides two approaches:
  1. MultiLabelEmailClassifier - Custom model with explicit sigmoid heads
  2. load_simple_model() - Uses HF's built-in multi_label_classification support

Both use distilbert-base-multilingual-cased as the backbone.
"""

import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    PreTrainedModel,
)

MODEL_NAME = "distilbert-base-multilingual-cased"
LABEL_COLUMNS = ["important", "actionable", "time_sensitive", "financial", "automated"]
NUM_LABELS = len(LABEL_COLUMNS)


class MultiLabelEmailClassifier(PreTrainedModel):
    """
    DistilBERT with independent sigmoid heads for multi-label classification.
    Uses BCEWithLogitsLoss for stable training.
    """

    config_class = AutoConfig

    def __init__(self, config, num_labels=NUM_LABELS, label_names=None):
        super().__init__(config)
        self.num_labels = num_labels
        self.label_names = label_names or [f"label_{i}" for i in range(num_labels)]

        self.distilbert = AutoModel.from_config(config)
        self.dropout = nn.Dropout(config.seq_classif_dropout)
        self.classifier = nn.Linear(config.hidden_size, num_labels)

        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0]  # [CLS] token
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)

        loss = None
        if labels is not None:
            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(logits, labels.float())

        return {"loss": loss, "logits": logits}


def load_simple_model(model_name=MODEL_NAME, num_labels=NUM_LABELS):
    """Load the model using HF's built-in multi-label support (recommended)."""
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type="multi_label_classification",
    )
