"""Optional local cross-encoder for scoring a state and each option together."""

from threading import Lock

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class RelevanceReranker:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True,
        ).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("The reranker must return one relevance score per pair")
        self.lock = Lock()

    @torch.inference_mode()
    def score(self, state, labels):
        """Return a relevance score per label and the number of input tokens."""
        logits, tokens = [], 0
        with self.lock:
            for i in range(0, len(labels), 16):
                batch = labels[i:i + 16]
                inputs = self.tokenizer(
                    [state] * len(batch), batch, padding=True, truncation=True,
                    max_length=128, return_tensors="pt",
                )
                tokens += inputs.attention_mask.sum().item()
                logits.append(self.model(**inputs).logits.flatten())
        return torch.cat(logits), tokens
