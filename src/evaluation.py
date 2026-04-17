from __future__ import annotations

from typing import Any

from seqeval.metrics import classification_report, f1_score, precision_score, recall_score


def compute_overall_metrics(y_true: list[list[str]], y_pred: list[list[str]]) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "support": float(count_entities(y_true)),
    }


def compute_entity_type_metrics(y_true: list[list[str]], y_pred: list[list[str]]) -> list[dict[str, Any]]:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rows: list[dict[str, Any]] = []

    for entity_type, metrics in report.items():
        if entity_type in {"micro avg", "macro avg", "weighted avg"}:
            continue
        rows.append(
            {
                "entity_type": entity_type,
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1-score"]),
                "support": float(metrics["support"]),
            }
        )

    return rows


def count_entities(y_true: list[list[str]]) -> int:
    return sum(1 for labels in y_true for label in labels if label.startswith("B-"))


def extract_entities(tokens: list[str], labels: list[str]) -> list[dict[str, str]]:
    entities: list[dict[str, str]] = []
    current_tokens: list[str] = []
    current_type: str | None = None

    for token, label in zip(tokens, labels):
        if label == "O":
            if current_tokens and current_type is not None:
                entities.append({"type": current_type, "text": " ".join(current_tokens)})
            current_tokens = []
            current_type = None
            continue

        prefix, entity_type = label.split("-", maxsplit=1)
        if prefix == "B" or entity_type != current_type:
            if current_tokens and current_type is not None:
                entities.append({"type": current_type, "text": " ".join(current_tokens)})
            current_tokens = [token]
            current_type = entity_type
        else:
            current_tokens.append(token)

    if current_tokens and current_type is not None:
        entities.append({"type": current_type, "text": " ".join(current_tokens)})

    return entities


def stringify_entities(tokens: list[str], labels: list[str]) -> str:
    entities = extract_entities(tokens, labels)
    if not entities:
        return ""
    return "; ".join(f"{entity['type']}: {entity['text']}" for entity in entities)
