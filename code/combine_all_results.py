#!/usr/bin/env python3
"""
Combine all model results into a single CSV file.
Includes direct, COT, and thinking modes for all models and datasets.
"""
import json
import re
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from aug import PARAM_NAMES, BINARY_AUGMENTATIONS

# Configuration
OUTPUT_DIR = Path(__file__).parent.parent / "output" / "sampling_20perc"
CSV_DIR = Path(__file__).parent.parent / "results"

# Get augmentation lists
SEVERITY_AUGS = sorted([a for a in PARAM_NAMES.keys() if a not in BINARY_AUGMENTATIONS])
BINARY_AUGS = sorted(BINARY_AUGMENTATIONS) + ['no_image']


def is_correct_direct(line: dict) -> bool:
    """Check correctness for direct prompting responses."""
    response = str(line.get('response', '')).strip().upper()
    answer = str(line.get('answer', '')).strip().upper()
    if not response or not answer:
        return False
    if response == answer:
        return True
    clean = response.lstrip('(').rstrip(')').rstrip('.').rstrip(':').strip()
    if len(clean) == 1 and clean == answer:
        return True
    if clean.startswith(answer) and (len(clean) == 1 or not clean[1].isalpha()):
        return True
    return False


def is_correct_cot(line: dict) -> bool:
    """Check correctness for COT responses."""
    response = str(line.get('response', '')).strip()
    answer = str(line.get('answer', '')).strip().upper()
    if not response or not answer:
        return False

    lines = response.strip().split('\n')
    last_line = lines[-1].strip().upper() if lines else ''
    clean_last = last_line.lstrip('(').rstrip(')').rstrip('.').rstrip(':').strip()
    if len(clean_last) == 1 and clean_last.isalpha():
        return clean_last == answer

    patterns = [
        r'(?:the\s+)?answer\s+is\s*:?\s*([A-J])',
        r'answer\s*:\s*([A-J])',
        r'therefore[,\s]+(?:the\s+answer\s+is\s+)?([A-J])',
        r'\*\*([A-J])\*\*\s*$',
    ]
    response_upper = response.upper()
    for pattern in patterns:
        matches = re.findall(pattern, response_upper, re.IGNORECASE)
        if matches:
            return matches[-1].upper() == answer
    return False


def is_correct_thinking(line: dict) -> bool:
    """Check correctness for Thinking model responses."""
    response = str(line.get('response', '')).strip()
    answer = str(line.get('answer', '')).strip().upper()
    if not response or not answer:
        return False

    if '</think>' in response:
        after_think = response.split('</think>')[-1].strip()
        if after_think:
            clean = after_think.upper().lstrip('(').rstrip(')').rstrip('.').rstrip(':').strip()
            if len(clean) == 1 and clean.isalpha():
                return clean == answer
            first_char = clean[0] if clean else ''
            if first_char.isalpha() and first_char in 'ABCDEFGHIJ':
                return first_char == answer
    return is_correct_cot(line)


def get_correct_fn(mode: str):
    if mode == 'thinking':
        return is_correct_thinking
    elif mode == 'cot':
        return is_correct_cot
    return is_correct_direct


def load_results(model_dir: str, dataset: str, prefix: str, is_correct_fn) -> dict:
    """Load all results for a model/dataset combination."""
    results = {}
    dataset_path = OUTPUT_DIR / model_dir / dataset

    if not dataset_path.exists():
        return results

    # Load baseline
    baseline_file = dataset_path / f"{prefix}none.jsonl"
    if baseline_file.exists():
        with open(baseline_file) as f:
            lines = [json.loads(l) for l in f]
            correct = sum(1 for l in lines if is_correct_fn(l))
            results['baseline'] = correct / len(lines) * 100 if lines else 0

    # Load severity-based augmentations
    for aug in SEVERITY_AUGS:
        for sev in [1, 3, 5]:
            aug_file = dataset_path / f"{prefix}{aug}_sev{sev}.jsonl"
            if aug_file.exists():
                with open(aug_file) as f:
                    lines = [json.loads(l) for l in f]
                    correct = sum(1 for l in lines if is_correct_fn(l))
                    results[(aug, sev)] = correct / len(lines) * 100 if lines else 0

    # Load binary augmentations
    for aug in BINARY_AUGS:
        aug_file = dataset_path / f"{prefix}{aug}.jsonl"
        if aug_file.exists():
            with open(aug_file) as f:
                lines = [json.loads(l) for l in f]
                correct = sum(1 for l in lines if is_correct_fn(l))
                results[(aug, 'binary')] = correct / len(lines) * 100 if lines else 0

    return results


def main():
    print("=" * 70)
    print("Combining all results into single CSV")
    print("=" * 70)

    CSV_DIR.mkdir(parents=True, exist_ok=True)

    # Define all models
    models = [
        # Direct mode - Qwen family
        ("Qwen3-VL-4B", "Qwen3-VL-4B-Instruct", "direct", "standard_direct_", "en_direct_", "Qwen"),
        ("Qwen3-VL-8B", "Qwen3-VL-8B-Instruct", "direct", "standard_direct_", "en_direct_", "Qwen"),
        ("Qwen3-VL-30B-A3B", "Qwen3-VL-30B-A3B-Instruct", "direct", "standard_direct_", "en_direct_", "Qwen"),
        ("Qwen3-VL-32B", "Qwen3-VL-32B-Instruct", "direct", "standard_direct_", "en_direct_", "Qwen"),

        # Thinking mode - Qwen family
        ("Qwen3-VL-4B-Thinking", "Qwen3-VL-4B-Thinking", "thinking", "standard_direct_", "en_direct_", "Qwen"),
        ("Qwen3-VL-8B-Thinking", "Qwen3-VL-8B-Thinking", "thinking", "standard_direct_", "en_direct_", "Qwen"),

        # COT mode - Qwen family
        ("Qwen3-VL-4B-COT", "cot/Qwen3-VL-4B-Instruct", "cot", "standard_cot_", "en_cot_", "Qwen"),
        ("Qwen3-VL-8B-COT", "cot/Qwen3-VL-8B-Instruct", "cot", "standard_cot_", "en_cot_", "Qwen"),

        # Direct mode - InternVL family
        ("InternVL3-8B", "InternVL3-8B-Instruct", "direct", "standard_direct_", "en_direct_", "InternVL"),
        ("InternVL3.5-4B", "InternVL3_5-4B-Instruct", "direct", "standard_direct_", "en_direct_", "InternVL"),
        ("InternVL3.5-8B", "InternVL3_5-8B-Instruct", "direct", "standard_direct_", "en_direct_", "InternVL"),
        ("InternVL3.5-14B", "InternVL3_5-14B-Instruct", "direct", "standard_direct_", "en_direct_", "InternVL"),

        # Direct mode - Molmo family
        ("Molmo2-4B", "Molmo2-4B", "direct", "standard_direct_", "en_direct_", "Molmo"),
        ("Molmo2-8B", "Molmo2-8B", "direct", "standard_direct_", "en_direct_", "Molmo"),

        # Direct mode - InternVL 38B
        ("InternVL3.5-38B", "InternVL3_5-38B-Instruct", "direct", "standard_direct_", "en_direct_", "InternVL"),

        # Direct mode - Gemma family
        ("Gemma3-12B", "gemma-3-12b-it", "direct", "standard_direct_", "en_direct_", "Gemma"),

        # Direct mode - GPT family (API)
        ("gpt-5.4-mini", "gpt-5.4-mini", "direct", "standard_direct_", "en_direct_", "GPT"),

        # Direct mode - Qwen 235B (MoE)
        ("Qwen3-VL-235B", "Qwen3-VL-235B-A22B-Instruct", "direct", "standard_direct_", "en_direct_", "Qwen"),

        # Direct mode - Claude family (API)
        ("claude-opus-4-6", "claude-opus-4-6", "direct", "standard_direct_", "en_direct_", "Claude"),
    ]

    datasets = ["MMMU_Pro", "MMBench"]

    all_rows = []

    for model_name, model_dir, mode, prefix_mmmu, prefix_mmb, family in models:
        is_correct_fn = get_correct_fn(mode)

        for dataset in datasets:
            prefix = prefix_mmmu if dataset == "MMMU_Pro" else prefix_mmb
            results = load_results(model_dir, dataset, prefix, is_correct_fn)

            if not results:
                continue

            baseline = results.get('baseline', 0)
            print(f"  {model_name} on {dataset}: baseline={baseline:.2f}%")

            # Add baseline row
            all_rows.append({
                'model': model_name,
                'family': family,
                'mode': mode,
                'dataset': dataset,
                'augmentation': 'none',
                'severity': 'baseline',
                'accuracy': round(baseline, 2),
                'drop': 0.0
            })

            # Add severity-based augmentations
            for aug in SEVERITY_AUGS:
                for sev in [1, 3, 5]:
                    val = results.get((aug, sev))
                    if val is not None:
                        all_rows.append({
                            'model': model_name,
                            'family': family,
                            'mode': mode,
                            'dataset': dataset,
                            'augmentation': aug,
                            'severity': sev,
                            'accuracy': round(val, 2),
                            'drop': round(baseline - val, 2)
                        })

            # Add binary augmentations
            for aug in BINARY_AUGS:
                val = results.get((aug, 'binary'))
                if val is not None:
                    all_rows.append({
                        'model': model_name,
                        'family': family,
                        'mode': mode,
                        'dataset': dataset,
                        'augmentation': aug,
                        'severity': 'binary',
                        'accuracy': round(val, 2),
                        'drop': round(baseline - val, 2)
                    })

    # Sort by model, dataset, drop
    all_rows.sort(key=lambda x: (x['model'], x['dataset'], -x['drop']))

    # Write combined CSV
    csv_path = CSV_DIR / "all_results.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'model', 'family', 'mode', 'dataset', 'augmentation', 'severity', 'accuracy', 'drop'
        ])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n{'=' * 70}")
    print(f"Total rows: {len(all_rows)}")
    print(f"Saved to: {csv_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
