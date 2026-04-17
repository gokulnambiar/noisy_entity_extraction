from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_loader import (
    download_and_prepare_dataset,
    iter_labels,
    iter_sentences,
    load_prepared_test_set,
    load_token_counts,
    save_json,
)
from src.evaluation import compute_entity_type_metrics, compute_overall_metrics, stringify_entities
from src.ner_model import TransformerNERModel
from src.noise_injection import NOISE_TYPES, NoiseConfig, generate_noisy_corpora, save_noise_config
from src.normalization import TokenNormalizer
from src.visualization import plot_entity_breakdown, plot_overall_f1, plot_recovery_gap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the noisy entity extraction robustness audit.")
    parser.add_argument("--max-examples", type=int, default=800, help="Number of test sentences to evaluate.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for model inference.")
    parser.add_argument("--seed", type=int, default=13, help="Random seed for synthetic noise.")
    parser.add_argument(
        "--model-name",
        type=str,
        default="dslim/distilbert-NER",
        help="Hugging Face token classification model.",
    )
    parser.add_argument("--force-download", action="store_true", help="Rebuild the prepared dataset cache.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    download_and_prepare_dataset(data_dir=data_dir, force=args.force_download)
    clean_examples = load_prepared_test_set(data_dir=data_dir, max_examples=args.max_examples)
    token_counts = load_token_counts(data_dir)

    model = TransformerNERModel(model_name=args.model_name, batch_size=args.batch_size)
    normalizer = TokenNormalizer(token_counts)
    noise_config = NoiseConfig(seed=args.seed)
    save_noise_config(output_dir=output_dir, config=noise_config)

    clean_tokens = iter_sentences(clean_examples)
    clean_labels = iter_labels(clean_examples)
    clean_predictions = model.predict(clean_tokens)
    clean_metrics = compute_overall_metrics(clean_labels, clean_predictions)
    clean_entity_metrics = compute_entity_type_metrics(clean_labels, clean_predictions)

    noisy_corpora = generate_noisy_corpora(clean_examples, noise_config)

    overall_rows: list[dict] = []
    per_entity_rows: list[dict] = []
    example_rows: list[dict] = []

    for noise_type in NOISE_TYPES:
        noisy_examples = noisy_corpora[noise_type]
        noisy_tokens = iter_sentences(noisy_examples)
        noisy_labels = iter_labels(noisy_examples)
        noisy_predictions = model.predict(noisy_tokens)

        normalized_tokens = [normalizer.normalize_tokens(tokens) for tokens in noisy_tokens]
        normalized_predictions = model.predict(normalized_tokens)

        overall_rows.extend(
            build_overall_rows(
                noise_type=noise_type,
                clean_metrics=clean_metrics,
                noisy_metrics=compute_overall_metrics(noisy_labels, noisy_predictions),
                normalized_metrics=compute_overall_metrics(noisy_labels, normalized_predictions),
            )
        )
        per_entity_rows.extend(
            build_per_entity_rows(
                noise_type=noise_type,
                clean_entity_metrics=clean_entity_metrics,
                noisy_entity_metrics=compute_entity_type_metrics(noisy_labels, noisy_predictions),
                normalized_entity_metrics=compute_entity_type_metrics(noisy_labels, normalized_predictions),
            )
        )
        example_rows.extend(
            build_example_rows(
                clean_examples=clean_examples,
                noisy_examples=noisy_examples,
                normalized_tokens=normalized_tokens,
                clean_predictions=clean_predictions,
                noisy_predictions=noisy_predictions,
                normalized_predictions=normalized_predictions,
                noise_type=noise_type,
                sample_size=3,
            )
        )

    overall_frame = pd.DataFrame(overall_rows).sort_values(["noise_type", "stage"]).reset_index(drop=True)
    per_entity_frame = pd.DataFrame(per_entity_rows).sort_values(
        ["noise_type", "entity_type", "stage"]
    ).reset_index(drop=True)
    example_frame = pd.DataFrame(example_rows)

    overall_frame.to_csv(output_dir / "overall_metrics.csv", index=False)
    per_entity_frame.to_csv(output_dir / "per_entity_metrics.csv", index=False)
    example_frame.to_csv(output_dir / "prediction_examples.csv", index=False)

    plot_overall_f1(overall_frame, output_dir)
    plot_recovery_gap(overall_frame, output_dir)

    most_damaging_noise = (
        overall_frame[overall_frame["stage"] == "noisy"]
        .sort_values("f1", ascending=True)
        .iloc[0]["noise_type"]
    )
    plot_entity_breakdown(per_entity_frame, most_damaging_noise, output_dir)

    save_json(
        output_dir / "run_metadata.json",
        {
            "model_name": args.model_name,
            "device": str(model.device),
            "max_examples": len(clean_examples),
            "noise_types": list(NOISE_TYPES),
        },
    )
    write_report(
        output_dir=output_dir,
        overall_metrics=overall_frame,
        most_damaging_noise=most_damaging_noise,
    )


def build_overall_rows(
    noise_type: str,
    clean_metrics: dict,
    noisy_metrics: dict,
    normalized_metrics: dict,
) -> list[dict]:
    return [
        {"noise_type": noise_type, "stage": "clean", **clean_metrics},
        {"noise_type": noise_type, "stage": "noisy", **noisy_metrics},
        {"noise_type": noise_type, "stage": "normalized", **normalized_metrics},
    ]


def build_per_entity_rows(
    noise_type: str,
    clean_entity_metrics: list[dict],
    noisy_entity_metrics: list[dict],
    normalized_entity_metrics: list[dict],
) -> list[dict]:
    rows = []
    for stage, metrics_list in (
        ("clean", clean_entity_metrics),
        ("noisy", noisy_entity_metrics),
        ("normalized", normalized_entity_metrics),
    ):
        for metrics in metrics_list:
            rows.append({"noise_type": noise_type, "stage": stage, **metrics})
    return rows


def build_example_rows(
    clean_examples,
    noisy_examples,
    normalized_tokens,
    clean_predictions,
    noisy_predictions,
    normalized_predictions,
    noise_type: str,
    sample_size: int,
) -> list[dict]:
    rows: list[dict] = []
    selected_indices = [
        index
        for index, (clean_example, noisy_example) in enumerate(zip(clean_examples, noisy_examples))
        if clean_example.tokens != noisy_example.tokens and any(label != "O" for label in noisy_example.labels)
    ][:sample_size]

    for index in selected_indices:
        clean_example = clean_examples[index]
        noisy_example = noisy_examples[index]
        rows.append(
            {
                "noise_type": noise_type,
                "sentence_id": clean_example.sentence_id,
                "original_sentence": " ".join(clean_example.tokens),
                "corrupted_sentence": " ".join(noisy_example.tokens),
                "normalized_sentence": " ".join(normalized_tokens[index]),
                "gold_entities": stringify_entities(noisy_example.tokens, noisy_example.labels),
                "clean_predicted_entities": stringify_entities(clean_example.tokens, clean_predictions[index]),
                "noisy_predicted_entities": stringify_entities(noisy_example.tokens, noisy_predictions[index]),
                "normalized_predicted_entities": stringify_entities(
                    normalized_tokens[index],
                    normalized_predictions[index],
                ),
            }
        )

    return rows


def write_report(output_dir: Path, overall_metrics: pd.DataFrame, most_damaging_noise: str) -> None:
    clean_f1 = overall_metrics.loc[overall_metrics["stage"] == "clean", "f1"].iloc[0]
    noisy_rows = overall_metrics[overall_metrics["stage"] == "noisy"].sort_values("f1")
    normalized_rows = overall_metrics[overall_metrics["stage"] == "normalized"].set_index("noise_type")

    lines = [
        "Noisy Entity Extraction Robustness Audit",
        "",
        f"Clean baseline F1: {clean_f1:.3f}",
        f"Most damaging corruption: {most_damaging_noise}",
        "",
    ]

    for row in noisy_rows.itertuples():
        normalized_f1 = normalized_rows.loc[row.noise_type, "f1"]
        lines.append(
            f"{row.noise_type}: noisy F1 {row.f1:.3f}, normalized F1 {normalized_f1:.3f}, recovery {normalized_f1 - row.f1:.3f}"
        )

    (output_dir / "metrics_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
