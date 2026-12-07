#!/usr/bin/env python3
r"""Evaluate the current Ukrainian CRNN OCR checkpoint without modifying it.

Run from the project root after copying this file to ``src``::

    .\.venv\Scripts\python.exe .\src\evaluate_ocr_metrics.py

The script mirrors ``train_rukopys.py`` preprocessing and page-level validation
split, then writes metrics, predictions, per-character TP/FP/FN/TN values and
plots to ``results/metrics/ocr_evaluation``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


INSERTION = "<INS>"
DELETION = "<DEL>"
OTHER = "<OTHER>"


class CRNN(nn.Module):
    """Architecture used by the supplied ``ukrainian_crnn.pth`` checkpoint."""

    def __init__(self, number_of_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.rnn = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
        )
        self.classifier = nn.Linear(256, number_of_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.cnn(images)
        features = features.mean(dim=2)
        features = features.permute(2, 0, 1)
        sequence, _ = self.rnn(features)
        return self.classifier(sequence)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CRNN OCR metrics on a page-separated validation set."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/ukrainian_crnn.pth"),
        help="Checkpoint to evaluate.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("dataset/rukopys_lines"),
        help="Dataset directory containing manifest.csv, images and labels.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/metrics/ocr_evaluation"),
        help="Output directory.",
    )
    parser.add_argument("--validation-part", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N validation samples; 0 evaluates all.",
    )
    return parser.parse_args()


def resolve_from_project(project_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_dir / path


def read_manifest(dataset_dir: Path) -> list[dict]:
    manifest_path = dataset_dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    rows: list[dict] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            image_path = dataset_dir / row["image"]
            label_path = dataset_dir / row["label"]
            if not image_path.exists() or not label_path.exists():
                continue
            text = unicodedata.normalize(
                "NFC", label_path.read_text(encoding="utf-8-sig").strip()
            )
            if not text:
                continue
            row["text"] = text
            row["image_path"] = image_path
            row["label_path"] = label_path
            rows.append(row)

    if not rows:
        raise RuntimeError("No valid rows were found in the manifest.")
    return rows


def split_by_pages(
    rows: list[dict], validation_part: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """Exactly mirrors the training script's group-wise split."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        key = (row.get("source", ""), row.get("page", ""))
        groups.setdefault(key, []).append(row)

    group_keys = list(groups)
    random.Random(seed).shuffle(group_keys)
    validation_groups_count = max(1, round(len(group_keys) * validation_part))
    validation_keys = set(group_keys[:validation_groups_count])

    training_rows: list[dict] = []
    validation_rows: list[dict] = []
    for key, items in groups.items():
        if key in validation_keys:
            validation_rows.extend(items)
        else:
            training_rows.extend(items)

    if not training_rows or not validation_rows:
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)
        validation_size = max(1, round(len(shuffled) * validation_part))
        validation_rows = shuffled[:validation_size]
        training_rows = shuffled[validation_size:]
    return training_rows, validation_rows


def prepare_image(
    image_path: Path, image_height: int, image_width: int
) -> torch.Tensor:
    with Image.open(image_path) as source:
        image = source.convert("L")
    image = ImageOps.autocontrast(image)
    original_width, original_height = image.size
    resized_width = round(original_width * image_height / max(original_height, 1))
    resized_width = min(image_width, max(16, resized_width))
    image = image.resize(
        (resized_width, image_height), Image.Resampling.LANCZOS
    )
    image_array = 1.0 - np.asarray(image, dtype=np.float32) / 255.0
    canvas = np.zeros((image_height, image_width), dtype=np.float32)
    canvas[:, :resized_width] = image_array
    return torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)


def decode_one(logits: torch.Tensor, characters: list[str]) -> str:
    indexes = torch.argmax(logits, dim=1)
    result: list[str] = []
    previous = -1
    for index in indexes.tolist():
        if index != 0 and index != previous:
            result.append(characters[index - 1])
        previous = index
    return "".join(result)


def edit_distance(left: list[str] | str, right: list[str] | str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[right_index - 1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def align_sequences(expected: str, prediction: str) -> list[tuple[str, str]]:
    """Levenshtein alignment, including explicit insertion/deletion classes."""
    n, m = len(expected), len(prediction)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j - 1] + (expected[i - 1] != prediction[j - 1]),
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    aligned: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            diagonal = dp[i - 1][j - 1] + (
                expected[i - 1] != prediction[j - 1]
            )
            if dp[i][j] == diagonal:
                aligned.append((expected[i - 1], prediction[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned.append((expected[i - 1], DELETION))
            i -= 1
            continue
        aligned.append((INSERTION, prediction[j - 1]))
        j -= 1

    aligned.reverse()
    return aligned


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def display_symbol(symbol: str) -> str:
    replacements = {
        " ": "␠",
        "\t": "⇥",
        INSERTION: "INS",
        DELETION: "DEL",
        OTHER: "OTHER",
    }
    return replacements.get(symbol, symbol)


def save_confusion_csv(
    path: Path,
    labels: list[str],
    confusion: Counter[tuple[str, str]],
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true\\pred", *labels])
        for true_label in labels:
            writer.writerow(
                [true_label]
                + [confusion[(true_label, predicted)] for predicted in labels]
            )


def save_confusion_plot(
    path: Path,
    true_values: list[str],
    predicted_values: list[str],
    support: Counter[str],
) -> None:
    real_labels = [label for label in support if label != INSERTION]
    top_real = [
        label for label, _ in sorted(
            ((label, support[label]) for label in real_labels),
            key=lambda item: (-item[1], item[0]),
        )[:24]
    ]
    plot_labels = top_real + [OTHER, DELETION, INSERTION]
    index = {label: position for position, label in enumerate(plot_labels)}
    matrix = np.zeros((len(plot_labels), len(plot_labels)), dtype=np.float64)

    def mapped(label: str) -> str:
        return label if label in index else OTHER

    for true_label, predicted_label in zip(true_values, predicted_values):
        matrix[index[mapped(true_label)], index[mapped(predicted_label)]] += 1

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix),
        where=row_sums != 0,
    )

    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(plot_labels)))
    axis.set_yticks(range(len(plot_labels)))
    axis.set_xticklabels(
        [display_symbol(label) for label in plot_labels], rotation=90
    )
    axis.set_yticklabels([display_symbol(label) for label in plot_labels])
    axis.set_xlabel("Predicted symbol")
    axis.set_ylabel("True symbol")
    axis.set_title("Normalized confusion matrix (24 most frequent symbols)")
    figure.colorbar(image, ax=axis, label="Share of true-symbol occurrences")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def save_f2_plot(path: Path, rows: list[dict]) -> None:
    selected = sorted(rows, key=lambda row: (-row["support"], row["symbol"]))[:35]
    selected.reverse()
    figure, axis = plt.subplots(figsize=(10, 11))
    axis.barh(
        [display_symbol(row["symbol"]) for row in selected],
        [row["f2"] for row in selected],
        color="#2563eb",
    )
    axis.set_xlim(0, 1)
    axis.set_xlabel("F2 score")
    axis.set_ylabel("Symbol")
    axis.set_title("F2 by character (35 most frequent)")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    arguments = parse_arguments()
    project_dir = Path(__file__).resolve().parent.parent
    model_path = resolve_from_project(project_dir, arguments.model)
    dataset_dir = resolve_from_project(project_dir, arguments.dataset)
    output_dir = resolve_from_project(project_dir, arguments.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(max(1, arguments.threads))
    torch.manual_seed(arguments.seed)
    np.random.seed(arguments.seed)
    random.seed(arguments.seed)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    characters = list(checkpoint["characters"])
    image_height = int(checkpoint["image_height"])
    image_width = int(checkpoint["image_width"])

    model = CRNN(number_of_classes=len(characters) + 1)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    all_rows = read_manifest(dataset_dir)
    training_rows, validation_rows = split_by_pages(
        all_rows, arguments.validation_part, arguments.seed
    )
    if arguments.limit > 0:
        validation_rows = validation_rows[: arguments.limit]

    print(f"Model: {model_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Checkpoint training samples: {checkpoint.get('training_samples', 'unknown')}")
    print(f"Model alphabet: {len(characters)} symbols")
    print(f"Dataset rows: {len(all_rows)}")
    print(f"Training split (not evaluated): {len(training_rows)}")
    print(f"Validation split: {len(validation_rows)}")
    print()

    # Warm up CPU kernels so startup work does not distort model throughput.
    warmup = torch.zeros(1, 1, image_height, image_width)
    with torch.inference_mode():
        for _ in range(3):
            model(warmup)

    prediction_rows: list[dict] = []
    aligned_true: list[str] = []
    aligned_predicted: list[str] = []
    model_seconds = 0.0
    total_seconds = 0.0
    predicted_token_count = 0
    reference_characters = 0
    reference_words = 0
    word_errors = 0
    exact_lines = 0

    evaluation_start = time.perf_counter()
    for number, row in enumerate(validation_rows, start=1):
        total_start = time.perf_counter()
        image = prepare_image(row["image_path"], image_height, image_width)
        model_start = time.perf_counter()
        with torch.inference_mode():
            logits = model(image)
        elapsed_model = time.perf_counter() - model_start
        prediction = decode_one(logits[:, 0, :], characters)
        elapsed_total = time.perf_counter() - total_start

        expected = row["text"]
        alignment = align_sequences(expected, prediction)
        aligned_true.extend(item[0] for item in alignment)
        aligned_predicted.extend(item[1] for item in alignment)

        char_errors = edit_distance(expected, prediction)
        expected_words = expected.split()
        predicted_words = prediction.split()
        current_word_errors = edit_distance(expected_words, predicted_words)

        model_seconds += elapsed_model
        total_seconds += elapsed_total
        predicted_token_count += len(prediction)
        reference_characters += len(expected)
        reference_words += len(expected_words)
        word_errors += current_word_errors
        exact_lines += int(expected == prediction)

        prediction_rows.append(
            {
                "image": str(row["image_path"].relative_to(dataset_dir)),
                "source": row.get("source", ""),
                "page": row.get("page", ""),
                "expected": expected,
                "prediction": prediction,
                "character_errors": char_errors,
                "model_ms": elapsed_model * 1000,
                "end_to_end_ms": elapsed_total * 1000,
            }
        )

        if number % 25 == 0 or number == len(validation_rows):
            print(f"Evaluated {number}/{len(validation_rows)}")

    elapsed_evaluation = time.perf_counter() - evaluation_start
    if not prediction_rows:
        raise RuntimeError("The validation split is empty.")

    confusion: Counter[tuple[str, str]] = Counter(
        zip(aligned_true, aligned_predicted)
    )
    support: Counter[str] = Counter(aligned_true)
    total_aligned = len(aligned_true)
    substitutions = sum(
        1
        for true_label, predicted_label in zip(aligned_true, aligned_predicted)
        if true_label not in (INSERTION,)
        and predicted_label not in (DELETION,)
        and true_label != predicted_label
    )
    deletions = aligned_predicted.count(DELETION)
    insertions = aligned_true.count(INSERTION)
    matches = sum(
        true_label == predicted_label
        for true_label, predicted_label in zip(aligned_true, aligned_predicted)
    )
    total_errors = substitutions + deletions + insertions

    true_symbols = sorted(
        label for label in set(aligned_true) if label != INSERTION
    )
    per_character_rows: list[dict] = []
    for symbol in true_symbols:
        tp = confusion[(symbol, symbol)]
        fp = sum(
            count
            for (true_label, predicted_label), count in confusion.items()
            if predicted_label == symbol and true_label != symbol
        )
        fn = sum(
            count
            for (true_label, predicted_label), count in confusion.items()
            if true_label == symbol and predicted_label != symbol
        )
        tn = total_aligned - tp - fp - fn
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f2 = safe_divide(5 * precision * recall, 4 * precision + recall)
        per_character_rows.append(
            {
                "symbol": symbol,
                "support": support[symbol],
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
                "f2": f2,
            }
        )

    macro_precision = safe_divide(
        sum(row["precision"] for row in per_character_rows),
        len(per_character_rows),
    )
    balanced_accuracy = safe_divide(
        sum(row["recall"] for row in per_character_rows),
        len(per_character_rows),
    )
    macro_f2 = safe_divide(
        sum(row["f2"] for row in per_character_rows),
        len(per_character_rows),
    )
    total_tp = sum(row["tp"] for row in per_character_rows)
    total_fp = sum(row["fp"] for row in per_character_rows)
    total_fn = sum(row["fn"] for row in per_character_rows)
    micro_precision = safe_divide(total_tp, total_tp + total_fp)
    micro_recall = safe_divide(total_tp, total_tp + total_fn)
    micro_f2 = safe_divide(
        5 * micro_precision * micro_recall,
        4 * micro_precision + micro_recall,
    )

    character_error_rate = safe_divide(total_errors, reference_characters)
    alignment_accuracy = safe_divide(matches, total_aligned)
    exact_line_accuracy = safe_divide(exact_lines, len(prediction_rows))
    word_error_rate = safe_divide(word_errors, reference_words)
    model_tokens_per_second = safe_divide(predicted_token_count, model_seconds)
    end_to_end_tokens_per_second = safe_divide(
        predicted_token_count, total_seconds
    )

    checkpoint_symbols = set(characters)
    unsupported_counts = Counter(
        character
        for row in validation_rows
        for character in row["text"]
        if character not in checkpoint_symbols
    )

    metrics = {
        "definitions": {
            "accuracy": "correct aligned character pairs / all aligned pairs",
            "balanced_accuracy": "mean recall across true character classes",
            "macro_f2": "unweighted mean per-character F2; recall has 4x weight",
            "tokens_per_second": "decoded OCR characters per second; not LLM tokens/s",
        },
        "model": str(model_path),
        "dataset": str(dataset_dir),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_training_samples": checkpoint.get("training_samples"),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "alphabet_size": len(characters),
        "dataset_rows": len(all_rows),
        "training_split_rows": len(training_rows),
        "validation_rows": len(validation_rows),
        "reference_characters": reference_characters,
        "predicted_characters": predicted_token_count,
        "matches": matches,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "accuracy": alignment_accuracy,
        "exact_line_accuracy": exact_line_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_f2": macro_f2,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f2": micro_f2,
        "cer": character_error_rate,
        "character_accuracy_1_minus_cer": max(0.0, 1.0 - character_error_rate),
        "wer": word_error_rate,
        "average_model_ms_per_image": 1000 * safe_divide(
            model_seconds, len(prediction_rows)
        ),
        "average_end_to_end_ms_per_image": 1000 * safe_divide(
            total_seconds, len(prediction_rows)
        ),
        "model_characters_per_second": model_tokens_per_second,
        "end_to_end_characters_per_second": end_to_end_tokens_per_second,
        "evaluation_wall_seconds": elapsed_evaluation,
        "unsupported_validation_symbols": dict(unsupported_counts.most_common()),
    }

    predictions_path = output_dir / "predictions.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as file:
        fieldnames = list(prediction_rows[0])
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(prediction_rows)

    character_metrics_path = output_dir / "per_character_metrics.csv"
    with character_metrics_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "symbol",
                "support",
                "tp",
                "fp",
                "fn",
                "tn",
                "precision",
                "recall",
                "f2",
            ],
        )
        writer.writeheader()
        writer.writerows(per_character_rows)

    all_confusion_labels = sorted(
        set(aligned_true) | set(aligned_predicted),
        key=lambda label: (label in (INSERTION, DELETION), label),
    )
    save_confusion_csv(
        output_dir / "confusion_matrix.csv", all_confusion_labels, confusion
    )
    save_confusion_plot(
        output_dir / "confusion_matrix.png",
        aligned_true,
        aligned_predicted,
        support,
    )
    save_f2_plot(output_dir / "f2_by_character.png", per_character_rows)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_lines = [
        "OCR EVALUATION SUMMARY",
        "=" * 28,
        f"Validation samples: {len(validation_rows)}",
        f"Accuracy: {alignment_accuracy:.4f} ({alignment_accuracy * 100:.2f}%)",
        f"Balanced accuracy: {balanced_accuracy:.4f} ({balanced_accuracy * 100:.2f}%)",
        f"Macro F2: {macro_f2:.4f}",
        f"Micro F2: {micro_f2:.4f}",
        f"CER: {character_error_rate:.4f} ({character_error_rate * 100:.2f}%)",
        f"WER: {word_error_rate:.4f} ({word_error_rate * 100:.2f}%)",
        f"Exact line accuracy: {exact_line_accuracy:.4f} ({exact_line_accuracy * 100:.2f}%)",
        f"Matches / substitutions / deletions / insertions: "
        f"{matches} / {substitutions} / {deletions} / {insertions}",
        f"Average model time: {metrics['average_model_ms_per_image']:.2f} ms/image",
        f"Average end-to-end OCR time: "
        f"{metrics['average_end_to_end_ms_per_image']:.2f} ms/image",
        f"Model speed: {model_tokens_per_second:.2f} decoded characters/s",
        f"End-to-end OCR speed: {end_to_end_tokens_per_second:.2f} decoded characters/s",
        "",
        "Important: OCR characters/s are not directly comparable to an LLM's tok/s.",
        f"Unsupported symbols in validation labels: {dict(unsupported_counts.most_common())}",
    ]
    report_path = output_dir / "summary.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print()
    print("\n".join(report_lines))
    print()
    print(f"Results saved to: {output_dir}")
    print(f"Main report: {report_path}")
    print(f"Metrics JSON: {metrics_path}")
    print(f"Confusion plot: {output_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
