from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import requests
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

DEFAULT_MODEL_ID = "dslim/distilbert-NER"
DEFAULT_MODEL_CACHE_DIR = Path("/tmp/noisy_entity_extraction_distilbert_ner")
DEFAULT_MODEL_FILES = (
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "vocab.txt",
    "model.safetensors",
)


class TransformerNERModel:
    def __init__(self, model_name: str, batch_size: int = 8) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = select_device()
        resolved_model_source, local_files_only = resolve_model_source(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(resolved_model_source, local_files_only=local_files_only)
        self.model = AutoModelForTokenClassification.from_pretrained(
            resolved_model_source,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()

    def predict(self, token_batches: Sequence[Sequence[str]]) -> list[list[str]]:
        predictions: list[list[str]] = []

        for start in range(0, len(token_batches), self.batch_size):
            batch_tokens = list(token_batches[start : start + self.batch_size])
            encoded = self.tokenizer(
                batch_tokens,
                is_split_into_words=True,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            word_ids_per_row = [encoded.word_ids(batch_index=index) for index in range(len(batch_tokens))]
            model_inputs = {name: tensor.to(self.device) for name, tensor in encoded.items()}

            with torch.no_grad():
                logits = self.model(**model_inputs).logits.detach().cpu().numpy()

            for row_index, tokens in enumerate(batch_tokens):
                predictions.append(
                    decode_word_predictions(
                        token_logits=logits[row_index],
                        word_ids=word_ids_per_row[row_index],
                        id_to_label=self.model.config.id2label,
                        word_count=len(tokens),
                    )
                )

        return predictions


def decode_word_predictions(
    token_logits: np.ndarray,
    word_ids: list[int | None],
    id_to_label: dict[int, str],
    word_count: int,
) -> list[str]:
    aggregated_logits: list[list[np.ndarray]] = [[] for _ in range(word_count)]

    for token_index, word_id in enumerate(word_ids):
        if word_id is None or word_id >= word_count:
            continue
        aggregated_logits[word_id].append(token_logits[token_index])

    predicted_labels: list[str] = []
    for word_logit_group in aggregated_logits:
        if not word_logit_group:
            predicted_labels.append("O")
            continue
        mean_logits = np.vstack(word_logit_group).mean(axis=0)
        predicted_labels.append(id_to_label[int(mean_logits.argmax())])

    return repair_bio_sequence(predicted_labels)


def repair_bio_sequence(labels: list[str]) -> list[str]:
    repaired_labels: list[str] = []
    previous_entity_type: str | None = None

    for label in labels:
        if label == "O":
            repaired_labels.append(label)
            previous_entity_type = None
            continue

        prefix, entity_type = label.split("-", maxsplit=1)
        if prefix == "I" and previous_entity_type != entity_type:
            repaired_labels.append(f"B-{entity_type}")
        else:
            repaired_labels.append(label)
        previous_entity_type = entity_type

    return repaired_labels


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_model_source(model_name: str) -> tuple[str, bool]:
    model_path = Path(model_name).expanduser()
    if model_path.exists():
        return str(model_path), True

    if model_name == DEFAULT_MODEL_ID:
        ensure_default_model_downloaded(DEFAULT_MODEL_CACHE_DIR)
        return str(DEFAULT_MODEL_CACHE_DIR), True

    return model_name, False


def ensure_default_model_downloaded(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)

    for filename in DEFAULT_MODEL_FILES:
        target_path = target_dir / filename
        if target_path.exists():
            continue
        download_model_file(filename, target_path)


def download_model_file(filename: str, target_path: Path) -> None:
    url = f"https://huggingface.co/{DEFAULT_MODEL_ID}/resolve/main/{filename}?download=1"
    temporary_path = target_path.with_suffix(target_path.suffix + ".part")

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with temporary_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)

    temporary_path.replace(target_path)
