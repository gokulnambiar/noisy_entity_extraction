from __future__ import annotations

import json
import random
import string
from dataclasses import asdict, dataclass
from pathlib import Path

from src.data_loader import SentenceExample

NOISE_TYPES = ("typo_noise", "token_dropout", "context_truncation", "casing_corruption")


@dataclass(frozen=True)
class NoiseConfig:
    seed: int = 13
    typo_token_fraction: float = 0.2
    token_dropout_rate: float = 0.2
    context_window: int = 1


def generate_noisy_corpora(
    examples: list[SentenceExample],
    config: NoiseConfig,
) -> dict[str, list[SentenceExample]]:
    noisy_corpora = {noise_type: [] for noise_type in NOISE_TYPES}

    for index, example in enumerate(examples):
        noisy_corpora["typo_noise"].append(
            SentenceExample(
                sentence_id=example.sentence_id,
                tokens=apply_typo_noise(example.tokens, config, random.Random(config.seed + 1_000 + index)),
                labels=list(example.labels),
            )
        )
        dropout_tokens, dropout_labels = apply_token_dropout(
            example.tokens,
            example.labels,
            config,
            random.Random(config.seed + 2_000 + index),
        )
        noisy_corpora["token_dropout"].append(
            SentenceExample(
                sentence_id=example.sentence_id,
                tokens=dropout_tokens,
                labels=dropout_labels,
            )
        )
        truncate_tokens, truncate_labels = apply_context_truncation(example.tokens, example.labels, config)
        noisy_corpora["context_truncation"].append(
            SentenceExample(
                sentence_id=example.sentence_id,
                tokens=truncate_tokens,
                labels=truncate_labels,
            )
        )
        noisy_corpora["casing_corruption"].append(
            SentenceExample(
                sentence_id=example.sentence_id,
                tokens=apply_casing_corruption(
                    example.tokens,
                    random.Random(config.seed + 4_000 + index),
                ),
                labels=list(example.labels),
            )
        )

    return noisy_corpora


def save_noise_config(output_dir: Path, config: NoiseConfig) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "noise_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")


def apply_typo_noise(tokens: list[str], config: NoiseConfig, rng: random.Random) -> list[str]:
    noisy_tokens = list(tokens)
    candidate_indices = [index for index, token in enumerate(tokens) if token.isalpha() and len(token) >= 4]
    if not candidate_indices:
        return noisy_tokens

    sample_size = max(1, round(len(candidate_indices) * config.typo_token_fraction))
    selected_indices = rng.sample(candidate_indices, k=min(sample_size, len(candidate_indices)))

    for index in selected_indices:
        noisy_tokens[index] = introduce_typo(noisy_tokens[index], rng)

    return noisy_tokens


def apply_token_dropout(
    tokens: list[str],
    labels: list[str],
    config: NoiseConfig,
    rng: random.Random,
) -> tuple[list[str], list[str]]:
    candidate_indices = [index for index, label in enumerate(labels) if label == "O"]
    if not candidate_indices:
        return list(tokens), list(labels)

    sample_size = max(1, round(len(candidate_indices) * config.token_dropout_rate))
    dropped_indices = set(rng.sample(candidate_indices, k=min(sample_size, len(candidate_indices))))

    kept_tokens = [token for index, token in enumerate(tokens) if index not in dropped_indices]
    kept_labels = [label for index, label in enumerate(labels) if index not in dropped_indices]

    if not kept_tokens:
        return list(tokens), list(labels)

    return kept_tokens, kept_labels


def apply_context_truncation(
    tokens: list[str],
    labels: list[str],
    config: NoiseConfig,
) -> tuple[list[str], list[str]]:
    entity_indices = [index for index, label in enumerate(labels) if label != "O"]
    if not entity_indices:
        return list(tokens), list(labels)

    retained_indices: set[int] = set()
    for index in entity_indices:
        start = max(0, index - config.context_window)
        stop = min(len(tokens), index + config.context_window + 1)
        retained_indices.update(range(start, stop))

    ordered_indices = sorted(retained_indices)
    truncated_tokens = [tokens[index] for index in ordered_indices]
    truncated_labels = [labels[index] for index in ordered_indices]

    return truncated_tokens, truncated_labels


def apply_casing_corruption(tokens: list[str], rng: random.Random) -> list[str]:
    corrupted_tokens = []
    for token in tokens:
        if not any(character.isalpha() for character in token):
            corrupted_tokens.append(token)
            continue
        if rng.random() < 0.7:
            corrupted_tokens.append(token.lower())
        else:
            corrupted_tokens.append("".join(toggle_case(character, index) for index, character in enumerate(token)))
    return corrupted_tokens


def introduce_typo(token: str, rng: random.Random) -> str:
    if len(token) < 2:
        return token

    operation = rng.choice(["swap", "delete", "insert"])
    characters = list(token)

    if operation == "swap" and len(characters) >= 2:
        position = rng.randrange(len(characters) - 1)
        characters[position], characters[position + 1] = characters[position + 1], characters[position]
        return "".join(characters)

    if operation == "delete" and len(characters) >= 4:
        position = rng.randrange(len(characters))
        del characters[position]
        return "".join(characters)

    position = rng.randrange(len(characters) + 1)
    inserted_character = rng.choice(string.ascii_lowercase)
    characters.insert(position, inserted_character)
    return "".join(characters)


def toggle_case(character: str, index: int) -> str:
    if not character.isalpha():
        return character
    return character.upper() if index % 2 == 0 else character.lower()
