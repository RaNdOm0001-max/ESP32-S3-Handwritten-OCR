"""Evaluate unchanged TrOCR with two fixed preprocessing paths on frozen TFT data.

Reads 30 user-provided labels and images. Neither the board nor CRNN is needed.
No model weights or live OCR files are changed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "dataset" / "tft_holdout_30"
OUT = PROJECT / "results" / "metrics" / "tft_holdout_30"
FIELDS = ("trial_id", "reference", "method", "sha256", "image", "baseline",
          "baseline_done", "crop_square", "crop_square_done",
          "baseline_edits", "crop_square_edits")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip()).casefold()


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def crop_square(image):
    """Exactly the fixed method used in the 26-frame development experiment."""
    from PIL import Image, ImageOps

    gray = ImageOps.autocontrast(ImageOps.grayscale(image))
    mask = gray.point(lambda pixel: 255 if pixel < 200 else 0)
    box = mask.getbbox()
    if box is None:
        raise ValueError("Порожній кадр TFT")
    x0 = max(0, box[0] - 12)
    y0 = max(0, box[1] - 12)
    x1 = min(gray.width, box[2] + 12)
    y1 = min(gray.height, box[3] + 12)
    cropped = gray.crop((x0, y0, x1, y1))
    side = max(cropped.size) + 24
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(cropped, ((side - cropped.width) // 2,
                           (side - cropped.height) // 2))
    return canvas


def frozen_rows():
    expected_path = DATASET / "expected_dataset.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    manifest = DATASET / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        labels = list(csv.DictReader(stream))
    records = expected["records"]
    if len(labels) != 30 or len(records) != 30:
        raise ValueError("Потрібно рівно 30 кадрів та 30 еталонів.")
    rows = []
    for i, item in enumerate(labels, 1):
        trial = f"T{i:03d}"
        if item["trial_id"] != trial:
            raise ValueError(f"Невірний порядок міток: {trial}")
        fixed = records[trial]
        if any(item[key] != fixed[key] for key in ("image", "reference", "method")):
            raise ValueError(f"Змінено перевірений еталон {trial}; спочатку погодьте зміну підпису.")
        image_path = DATASET / item["image"]
        if not image_path.is_file() or digest(image_path) != fixed["sha256"]:
            raise ValueError(f"Кадр {trial} відсутній або змінений: {image_path}")
        rows.append({"trial_id": trial, "reference": item["reference"],
                     "method": item["method"], "image": item["image"],
                     "sha256": fixed["sha256"], "baseline": "", "baseline_done": "",
                     "crop_square": "", "crop_square_done": "", "path": image_path})
    if {row["method"] for row in rows} != {"finger"}:
        raise ValueError("Цей набір мав бути написаний пальцем; не змішуйте способи введення.")
    by_word = defaultdict(list)
    for row in rows:
        by_word[normalize(row["reference"])].append(row)
    if len(by_word) != 15 or any(len(part) != 2 for part in by_word.values()):
        raise ValueError("Потрібно 15 різних слів, кожне двічі.")
    return rows, expected["model_snapshot"]


def progress_path():
    return OUT / "predictions.csv"


def write_progress(rows):
    temp = OUT / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, progress_path())


def restore_progress(rows):
    if not progress_path().exists():
        return
    with progress_path().open(encoding="utf-8-sig", newline="") as source:
        old = list(csv.DictReader(source))
    if len(old) != len(rows):
        raise ValueError("Старий predictions.csv має інший розмір; перевірте вихідну папку.")
    for row, saved in zip(rows, old):
        if any(row[key] != saved[key] for key in
               ("trial_id", "reference", "method", "image", "sha256")):
            raise ValueError("Змінився набір даних під час оцінювання.")
        for key in ("baseline", "baseline_done", "crop_square", "crop_square_done"):
            row[key] = saved[key]


def metric(rows, prediction_key):
    chars = sum(len(normalize(row["reference"])) for row in rows)
    errors = sum(row[prediction_key + "_edits"] for row in rows)
    exact = sum(normalize(row["reference"]) == normalize(row[prediction_key]) for row in rows)
    # Each reference is exactly one word. Splitting predictions retains extra words.
    word_errors = sum(distance(normalize(row["reference"]).split(),
                               normalize(row[prediction_key]).split()) for row in rows)
    return {"n": len(rows), "reference_characters": chars, "character_errors": errors,
            "cer": errors / chars, "exact": exact, "exact_rate": exact / len(rows),
            "word_errors": word_errors, "wer": word_errors / len(rows)}


def percentile(sorted_values, p):
    pos = p * (len(sorted_values) - 1)
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] * (upper - pos) + sorted_values[upper] * (pos - lower)


def analyze(rows, model_snapshot):
    for row in rows:
        for name in ("baseline", "crop_square"):
            row[name + "_edits"] = distance(normalize(row["reference"]), normalize(row[name]))
    write_progress(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[normalize(row["reference"])].append(row)
    clusters = list(grouped.values())
    rng = random.Random(20261205)
    cer_deltas, exact_deltas = [], []
    for _ in range(10000):
        sampled = [row for group in rng.choices(clusters, k=15) for row in group]
        base, crop = metric(sampled, "baseline"), metric(sampled, "crop_square")
        cer_deltas.append(100 * (crop["cer"] - base["cer"]))
        exact_deltas.append(100 * (crop["exact_rate"] - base["exact_rate"]))
    cer_deltas.sort()
    exact_deltas.sort()
    base, crop = metric(rows, "baseline"), metric(rows, "crop_square")
    result = {
        "scope": "30 new finger-written TFT frames; independent of the 26-frame preprocessing development set; one writer, two repetitions per word; descriptive inference",
        "model_snapshot": model_snapshot,
        "methods": {"baseline": "autocontrast grayscale, then same TrOCR prepare_image",
                    "crop_square": "autocontrast grayscale, ink threshold 200, 12px crop margin and 12px square canvas margin, then same TrOCR prepare_image"},
        "normalization": "NFC, strip at ends, casefold; punctuation retained",
        "bootstrap": "10000 paired cluster bootstrap resamples of 15 word groups (both repetitions together); 95% percentile interval, seed 20261205",
        "baseline": base, "crop_square": crop,
        "crop_minus_baseline_cer_pp": 100 * (crop["cer"] - base["cer"]),
        "crop_minus_baseline_cer_pp_ci95": [percentile(cer_deltas, .025), percentile(cer_deltas, .975)],
        "crop_minus_baseline_exact_pp": 100 * (crop["exact_rate"] - base["exact_rate"]),
        "crop_minus_baseline_exact_pp_ci95": [percentile(exact_deltas, .025), percentile(exact_deltas, .975)],
    }
    (OUT / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["30 нових TFT-кадрів, один автор і спосіб введення — пальцем; модель та її параметри незмінні.",
             f"Модель TrOCR: {model_snapshot}",
             "Еталони зафіксовані до OCR, 15 слів по два повторення. Регістр не враховано.",
             f"Звичайна підготовка: CER {100*base['cer']:.2f}% ({base['character_errors']}/{base['reference_characters']}), WER {100*base['wer']:.2f}%, повних збігів {base['exact']}/30.",
             f"Обрізання + квадратне поле: CER {100*crop['cer']:.2f}% ({crop['character_errors']}/{crop['reference_characters']}), WER {100*crop['wer']:.2f}%, повних збігів {crop['exact']}/30.",
             f"Різниця CER (обрізання мінус звичайна): {result['crop_minus_baseline_cer_pp']:+.2f} в.п.; описовий 95% bootstrap [{result['crop_minus_baseline_cer_pp_ci95'][0]:+.2f}; {result['crop_minus_baseline_cer_pp_ci95'][1]:+.2f}] в.п.",
             f"Різниця повних збігів: {result['crop_minus_baseline_exact_pp']:+.2f} в.п.; описовий 95% bootstrap [{result['crop_minus_baseline_exact_pp_ci95'][0]:+.2f}; {result['crop_minus_baseline_exact_pp_ci95'][1]:+.2f}] в.п.",
             "Від’ємна різниця CER означає менше помилок після обрізання. Набір невеликий, один автор; узагальнення на інших авторів потребує окремої перевірки."]
    summary = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print("Звіти:", OUT)


def main():
    rows, expected_snapshot = frozen_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    restore_progress(rows)
    sys.path.insert(0, str(PROJECT / "src"))
    from PIL import Image, ImageOps
    from trocr_touch import find_model_directory, load_trocr, recognize_trocr

    snapshot = find_model_directory().resolve().name
    if snapshot != expected_snapshot:
        raise ValueError(f"Змінено модель TrOCR: {snapshot} != {expected_snapshot}")
    print("Перевірено 30 підписів і 30 SHA256 кадрів. Плата не потрібна.")
    load_trocr()
    for i, row in enumerate(rows, 1):
        with Image.open(row["path"]) as source:
            if source.size != (320, 240):
                raise ValueError(f"Неправильний розмір кадру {row['trial_id']}")
            base_image = ImageOps.autocontrast(ImageOps.grayscale(source))
            crop_image = crop_square(source)
        for name, prepared in (("baseline", base_image), ("crop_square", crop_image)):
            if row[name + "_done"] == "1":
                continue
            temp_path = OUT / f"{name}_prepared.png"
            prepared.save(temp_path)
            row[name] = str(recognize_trocr(temp_path))
            row[name + "_done"] = "1"
            write_progress(rows)
        print(f"{i}/30 {row['trial_id']}: {row['reference']!r} | "
              f"звичайно {row['baseline']!r} | з обрізанням {row['crop_square']!r}", flush=True)
    for name in ("baseline", "crop_square"):
        (OUT / f"{name}_prepared.png").unlink(missing_ok=True)
    analyze(rows, snapshot)


if __name__ == "__main__":
    main()
