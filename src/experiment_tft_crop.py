r"""Compare saved TrOCR baseline with one new image preprocessing method.

Run on the user's project, from D:\Project_esp32_draw:
  .\.venv\Scripts\python.exe .\src\experiment_tft_crop.py

This is a development-set experiment. It NEVER replaces live OCR settings.
The 26 existing single-line images are not an independent final test.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
LABELS = PROJECT / "dataset" / "touch_labels_reviewed_fixed.csv"
BASELINE = PROJECT / "results" / "metrics" / "tft_pilot_27"
OUT = PROJECT / "results" / "metrics" / "tft_crop_experiment"
FIELDS = ("image", "reference", "group", "baseline", "crop_square",
          "baseline_edits", "crop_square_edits")


def clean(value):
    return unicodedata.normalize("NFC", value.strip()).casefold()


def distance(a, b):
    old = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        new = [i]
        for j, char_b in enumerate(b, 1):
            new.append(min(new[-1] + 1, old[j] + 1,
                           old[j - 1] + (char_a != char_b)))
        old = new
    return old[-1]


def crop_square(image):
    """One fixed candidate: crop visible ink, then preserve aspect in a square."""
    from PIL import Image, ImageOps

    gray = ImageOps.autocontrast(ImageOps.grayscale(image))
    mask = gray.point(lambda pixel: 255 if pixel < 200 else 0)
    box = mask.getbbox()
    if box is None:
        raise ValueError("Empty TFT frame")
    # Keep a fixed 12px safety margin; clipping at the original edge is reported
    # by the source images themselves and cannot be repaired here.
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


def load_rows():
    if not LABELS.is_file():
        raise FileNotFoundError(LABELS)
    if not (BASELINE / "predictions.csv").is_file():
        raise FileNotFoundError(BASELINE / "predictions.csv")
    baseline_meta = json.loads((BASELINE / "metrics.json").read_text(encoding="utf-8"))
    baseline = {}
    with (BASELINE / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["image"] in baseline:
                raise ValueError("Duplicate baseline image: " + row["image"])
            baseline[row["image"]] = row
    rows = []
    with LABELS.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            name = Path(item["image"].replace("\\", "/")).name
            reference = item["text"].strip()
            if not reference or len(reference.split()) > 1:
                continue  # The existing two-line phrase is outside line OCR scope.
            if name not in baseline or baseline[name]["reference"] != reference:
                raise ValueError(f"Changed label or missing baseline: {name}")
            source = PROJECT / "results" / "touch_capture" / "history" / name
            if not source.is_file():
                raise FileNotFoundError(source)
            rows.append({"image": name, "reference": reference,
                         "group": "number" if reference.isdecimal() else "word",
                         "baseline": baseline[name]["trocr"],
                         "path": source})
    if len(rows) != 26 or len({r["image"] for r in rows}) != 26:
        raise ValueError(f"Expected exactly 26 distinct labeled single-line frames; got {len(rows)}")
    for row in rows:
        row["baseline_edits"] = distance(clean(row["reference"]), clean(row["baseline"]))
    baseline_check = aggregate(rows, "baseline")
    if (baseline_check["errors"], baseline_check["reference_characters"],
            baseline_check["exact"]) != (36, 96, 9):
        raise ValueError("Saved baseline no longer matches the reviewed 26-frame pilot")
    return rows, baseline_meta


def write_predictions(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    temp = OUT / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(OUT / "predictions.csv")


def aggregate(rows, key):
    errors = sum(row[key + "_edits"] for row in rows)
    chars = sum(len(clean(row["reference"])) for row in rows)
    exact = sum(clean(row[key]) == clean(row["reference"]) for row in rows)
    return {"n": len(rows), "errors": errors, "reference_characters": chars,
            "cer": errors / chars, "exact": exact}


def interval(values):
    values.sort()
    def at(p):
        i = p * (len(values) - 1)
        lo = int(i)
        hi = min(lo + 1, len(values) - 1)
        return values[lo] * (hi - i) + values[hi] * (i - lo) if hi != lo else values[lo]
    return [at(.025), at(.975)]


def evaluate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[clean(row["reference"])].append(row)
    clusters = list(grouped.values())
    rng = random.Random(20261205)
    deltas = []
    for _ in range(10000):
        sample = [r for block in rng.choices(clusters, k=len(clusters)) for r in block]
        deltas.append(100 * (aggregate(sample, "crop_square")["cer"] -
                             aggregate(sample, "baseline")["cer"]))
    results = {}
    for name, subset in (("all", rows),
                         ("numbers", [r for r in rows if r["group"] == "number"]),
                         ("words", [r for r in rows if r["group"] == "word"])):
        results[name] = {"baseline": aggregate(subset, "baseline"),
                         "crop_square": aggregate(subset, "crop_square")}
    results["all"]["delta_cer_pp"] = 100 * (results["all"]["crop_square"]["cer"] -
                                             results["all"]["baseline"]["cer"])
    results["all"]["delta_cer_pp_ci95"] = interval(deltas)
    return results


def main():
    rows, old = load_rows()
    sys.path.insert(0, str(PROJECT / "src"))
    from PIL import Image
    from trocr_touch import find_model_directory, load_trocr, recognize_trocr

    snapshot = str(find_model_directory().resolve())
    old_snapshot = old.get("model_info", {}).get("trocr_snapshot")
    if old_snapshot != snapshot:
        raise ValueError("TrOCR model snapshot differs from the recorded baseline")
    OUT.mkdir(parents=True, exist_ok=True)
    input_path = OUT / "candidate_prepared.png"
    load_trocr()
    for i, row in enumerate(rows, 1):
        with Image.open(row["path"]) as image:
            prepared = crop_square(image)
            prepared.save(input_path)
        row["crop_square"] = str(recognize_trocr(input_path))
        ref = clean(row["reference"])
        row["crop_square_edits"] = distance(ref, clean(row["crop_square"]))
        write_predictions(rows)  # Keep progress if interrupted.
        print(f"{i}/26 {row['image']}: {row['reference']!r} | "
              f"було {row['baseline']!r} | стало {row['crop_square']!r}", flush=True)
    input_path.unlink(missing_ok=True)
    result = {"status": "development comparison, not independent confirmation",
              "question": "Does crop+white square padding reduce TrOCR CER on the same existing TFT frames?",
              "only_change": "baseline touch_ocr_trocr grayscale autocontrast vs crop visible ink with 12px margin and white square padding; all other model settings fixed",
              "model_snapshot": snapshot,
              "normalization": "NFC, strip, casefold",
              "bootstrap": "paired 10000 resamples of 23 distinct reference clusters, seed 20261205",
              "results": evaluate(rows)}
    (OUT / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    a = result["results"]["all"]
    low, high = a["delta_cer_pp_ci95"]
    message = (f"26 однорядкових TFT-кадрів; та сама TrOCR {Path(snapshot).name}\n"
               f"Базова підготовка: CER {a['baseline']['cer']*100:.2f}% "
               f"({a['baseline']['errors']}/{a['baseline']['reference_characters']}), "
               f"точних {a['baseline']['exact']}/26\n"
               f"Обрізання + квадратне поле: CER {a['crop_square']['cer']*100:.2f}% "
               f"({a['crop_square']['errors']}/{a['crop_square']['reference_characters']}), "
               f"точних {a['crop_square']['exact']}/26\n"
               f"Різниця CER: {a['delta_cer_pp']:+.2f} в.п.; "
               f"95% парний bootstrap [{low:+.2f}; {high:+.2f}] в.п.\n"
               "Це пошук налаштування на старих кадрах. Навіть за покращення "
               "потрібна окрема перевірка на нових кадрах до зміни живого OCR.\n")
    (OUT / "summary.txt").write_text(message, encoding="utf-8")
    print(message)
    print("Звіти:", OUT)


if __name__ == "__main__":
    main()
