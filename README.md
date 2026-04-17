# Noisy Entity Extraction

This project measures how a compact pretrained NER model behaves once CoNLL-2003 sentences are corrupted with realistic text noise. The pipeline starts from a clean baseline, adds a small set of controlled corruptions, applies lightweight cleanup, and compares entity extraction quality before and after recovery.

## Problem

Named entity systems usually look strongest on clean benchmark text. This project makes the failure mode visible when spelling, casing, and surrounding context drift away from the original input.

## Dataset

The evaluation uses the CoNLL-2003 English NER benchmark. The download step pulls the dataset through the Hugging Face `datasets` library, stores the cache inside `data/`, writes a prepared test split to `data/conll2003_test.jsonl`, and saves token counts from the training split for normalization.

## Baseline Setup

The baseline model is `dslim/distilbert-NER`, a compact token classification model fine-tuned for CoNLL-style entity tags. Inference runs directly on tokenized CoNLL sentences, and predictions are scored with entity-level precision, recall, and F1 using `seqeval`.

## Noise Types

- `typo_noise`: character swaps, deletions, and insertions on a fraction of alphabetic tokens
- `token_dropout`: removal of some nearby non-entity tokens
- `context_truncation`: keep only a narrow context window around entity spans
- `casing_corruption`: lowercasing and inconsistent capitalization

## Normalization

Recovery stays intentionally simple:

- restore the most common training-set casing for known words
- correct small token corruptions with a vocabulary-aware Damerau-Levenshtein match

This setup improves robustness in some cases, but it does not fully close the gap to clean-input performance.

## Outputs

Running the pipeline writes these artifacts to `outputs/`:

- `overall_metrics.csv`
- `per_entity_metrics.csv`
- `prediction_examples.csv`
- `metrics_report.txt`
- `overall_f1_by_noise.png`
- `recovery_gap_by_noise.png`
- `entity_type_f1.png`
- `noise_config.json`
- `run_metadata.json`

## Run

```bash
cd /Users/gokulnambiar/Codex/noisy_entity_extraction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data/download_data.py
python main.py
```

The default run evaluates the first 800 test sentences to keep runtime practical on a laptop. Use `python main.py --max-examples 3453` to score the full CoNLL-2003 test split.

On the first run, the script caches the default DistilBERT NER model under the system temporary directory instead of writing large model weights into the repository.
