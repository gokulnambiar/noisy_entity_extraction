from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from datasets import load_dataset

DATASET_NAME = "conll2003"
PREPARED_TEST_FILE = "conll2003_test.jsonl"
TOKEN_COUNTS_FILE = "token_counts.json"
DATASET_SUMMARY_FILE = "dataset_summary.json"


@dataclass(frozen=True)
class SentenceExample:
    sentence_id: str
    tokens: list[str]
    labels: list[str]


def download_and_prepare_dataset(data_dir: Path, force: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = data_dir / PREPARED_TEST_FILE
    token_counts_path = data_dir / TOKEN_COUNTS_FILE
    summary_path = data_dir / DATASET_SUMMARY_FILE

    if not force and prepared_path.exists() and token_counts_path.exists() and summary_path.exists():
        return

    load_kwargs = {"cache_dir": str(data_dir / "hf_cache")}
    if force:
        load_kwargs["download_mode"] = "force_redownload"

    dataset = load_dataset(DATASET_NAME, trust_remote_code=True, **load_kwargs)
    label_names = dataset["train"].features["ner_tags"].feature.names

    token_counts = Counter()
    for row in dataset["train"]:
        token_counts.update(row["tokens"])

    with prepared_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(dataset["test"]):
            record = {
                "sentence_id": f"test_{index:05d}",
                "tokens": row["tokens"],
                "labels": [label_names[tag] for tag in row["ner_tags"]],
            }
            handle.write(json.dumps(record) + "\n")

    summary = {
        "dataset": DATASET_NAME,
        "splits": {split_name: len(split_rows) for split_name, split_rows in dataset.items()},
        "label_names": label_names,
        "train_vocabulary_size": len(token_counts),
    }

    token_counts_path.write_text(json.dumps(dict(token_counts), indent=2, sort_keys=True), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def load_prepared_test_set(data_dir: Path, max_examples: int | None = None) -> list[SentenceExample]:
    prepared_path = data_dir / PREPARED_TEST_FILE
    if not prepared_path.exists():
        raise FileNotFoundError(f"Prepared dataset not found at {prepared_path}")

    examples: list[SentenceExample] = []
    with prepared_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            examples.append(
                SentenceExample(
                    sentence_id=record["sentence_id"],
                    tokens=record["tokens"],
                    labels=record["labels"],
                )
            )
            if max_examples is not None and len(examples) >= max_examples:
                break
    return examples


def load_token_counts(data_dir: Path) -> Counter[str]:
    token_counts_path = data_dir / TOKEN_COUNTS_FILE
    if not token_counts_path.exists():
        raise FileNotFoundError(f"Token counts not found at {token_counts_path}")

    with token_counts_path.open("r", encoding="utf-8") as handle:
        raw_counts = json.load(handle)
    return Counter({token: int(count) for token, count in raw_counts.items()})


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def iter_sentences(examples: Iterable[SentenceExample]) -> list[list[str]]:
    return [example.tokens for example in examples]


def iter_labels(examples: Iterable[SentenceExample]) -> list[list[str]]:
    return [example.labels for example in examples]
