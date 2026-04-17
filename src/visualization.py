from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGE_COLORS = {
    "clean": "#2E4057",
    "noisy": "#C0392B",
    "normalized": "#2E8B57",
}


def plot_overall_f1(overall_metrics: pd.DataFrame, output_dir: Path) -> None:
    noise_types = list(overall_metrics["noise_type"].unique())
    stage_order = ["clean", "noisy", "normalized"]
    positions = np.arange(len(noise_types))
    width = 0.24

    fig, axis = plt.subplots(figsize=(10, 6))
    for stage_index, stage in enumerate(stage_order):
        stage_frame = overall_metrics[overall_metrics["stage"] == stage]
        f1_values = [
            stage_frame.loc[stage_frame["noise_type"] == noise_type, "f1"].iloc[0]
            for noise_type in noise_types
        ]
        axis.bar(
            positions + (stage_index - 1) * width,
            f1_values,
            width=width,
            label=stage.title(),
            color=STAGE_COLORS[stage],
        )

    axis.set_xticks(positions)
    axis.set_xticklabels([noise_type.replace("_", "\n") for noise_type in noise_types])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Entity-level F1")
    axis.set_title("NER F1 on clean, corrupted, and normalized inputs")
    axis.legend(frameon=False)
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "overall_f1_by_noise.png", dpi=200)
    plt.close(fig)


def plot_recovery_gap(overall_metrics: pd.DataFrame, output_dir: Path) -> None:
    rows = []
    for noise_type in overall_metrics["noise_type"].unique():
        clean_f1 = overall_metrics.loc[
            (overall_metrics["noise_type"] == noise_type) & (overall_metrics["stage"] == "clean"),
            "f1",
        ].iloc[0]
        noisy_f1 = overall_metrics.loc[
            (overall_metrics["noise_type"] == noise_type) & (overall_metrics["stage"] == "noisy"),
            "f1",
        ].iloc[0]
        normalized_f1 = overall_metrics.loc[
            (overall_metrics["noise_type"] == noise_type) & (overall_metrics["stage"] == "normalized"),
            "f1",
        ].iloc[0]
        rows.append(
            {
                "noise_type": noise_type,
                "noisy_drop": clean_f1 - noisy_f1,
                "normalized_drop": clean_f1 - normalized_f1,
            }
        )

    gap_frame = pd.DataFrame(rows)
    positions = np.arange(len(gap_frame))
    width = 0.34

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.bar(
        positions - width / 2,
        gap_frame["noisy_drop"],
        width=width,
        label="Clean to noisy drop",
        color="#C0392B",
    )
    axis.bar(
        positions + width / 2,
        gap_frame["normalized_drop"],
        width=width,
        label="Clean to normalized drop",
        color="#2E8B57",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels([noise_type.replace("_", "\n") for noise_type in gap_frame["noise_type"]])
    axis.set_ylabel("F1 drop from clean baseline")
    axis.set_title("Recovery reduces but does not remove the robustness gap")
    axis.legend(frameon=False)
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "recovery_gap_by_noise.png", dpi=200)
    plt.close(fig)


def plot_entity_breakdown(
    per_entity_metrics: pd.DataFrame,
    noise_type: str,
    output_dir: Path,
) -> None:
    filtered = per_entity_metrics[per_entity_metrics["noise_type"] == noise_type].copy()
    if filtered.empty:
        return

    entity_types = list(filtered["entity_type"].unique())
    stage_order = ["clean", "noisy", "normalized"]
    positions = np.arange(len(entity_types))
    width = 0.24

    fig, axis = plt.subplots(figsize=(10, 6))
    for stage_index, stage in enumerate(stage_order):
        stage_frame = filtered[filtered["stage"] == stage]
        f1_values = [
            stage_frame.loc[stage_frame["entity_type"] == entity_type, "f1"].iloc[0]
            if not stage_frame.loc[stage_frame["entity_type"] == entity_type].empty
            else 0.0
            for entity_type in entity_types
        ]
        axis.bar(
            positions + (stage_index - 1) * width,
            f1_values,
            width=width,
            label=stage.title(),
            color=STAGE_COLORS[stage],
        )

    axis.set_xticks(positions)
    axis.set_xticklabels(entity_types)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Entity-level F1")
    axis.set_title(f"Entity-type F1 under {noise_type.replace('_', ' ')}")
    axis.legend(frameon=False)
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "entity_type_f1.png", dpi=200)
    plt.close(fig)
