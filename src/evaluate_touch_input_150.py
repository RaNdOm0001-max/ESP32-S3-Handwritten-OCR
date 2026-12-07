"""Compare finger and stylus on 150 frozen TFT captures with unchanged TrOCR.

Run from D:\\Project_esp32_draw after installing this package:
    .\\.venv\\Scripts\\python.exe .\\src\\evaluate_touch_input_150.py

The script verifies the original images/labels, saves each prediction immediately,
and can resume after Ctrl+C. No ESP32 connection or model training is required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "dataset" / "touch_input_150"
OUT = PROJECT / "results" / "metrics" / "touch_input_150"
MODEL_SNAPSHOT = "2f717bb4e44af7e5cabf553df2a9aae06322255e"
CSV_FIELDS = ("trial_id", "reference", "method", "repetition", "period",
              "image", "sha256", "prediction", "done", "character_edits",
              "word_edits", "exact")
FIXED_FIELDS = ("trial_id", "reference", "method", "repetition", "period", "image", "sha256")


def norm(value):
    return unicodedata.normalize("NFC", value.strip()).casefold()


def edit_distance(a, b):
    old = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, old[j] + 1, old[j - 1] + (x != y)))
        old = new
    return old[-1]


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dataset():
    expected = json.loads((DATASET / "expected_dataset.json").read_text(encoding="utf-8"))
    with (DATASET / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    plan = json.loads((DATASET / "plan.json").read_text(encoding="utf-8"))
    if len(rows) != 150 or len(plan) != 150 or len(expected["records"]) != 150:
        raise ValueError("Потрібно рівно 150 кадрів, підписів і пунктів плану")
    if expected["model_snapshot"] != MODEL_SNAPSHOT:
        raise ValueError("Невідповідність зафіксованої версії моделі")
    words = defaultdict(Counter)
    from PIL import Image
    for i, (row, scheduled, fixed) in enumerate(zip(rows, plan, expected["records"]), 1):
        if row.get("trial_id") != f"T{i:03d}" or any(row.get(k) != fixed[k] for k in FIXED_FIELDS):
            raise ValueError(f"Змінено еталон або порядок кадру T{i:03d}")
        if any(row[k] != scheduled[k] for k in
               ("trial_id", "reference", "method", "repetition", "period", "image")):
            raise ValueError(f"План і підписи не збігаються: T{i:03d}")
        path = DATASET / row["image"]
        if not path.is_file() or file_sha256(path) != row["sha256"]:
            raise ValueError(f"Зображення відсутнє або змінене: {path}")
        with Image.open(path) as im:
            if im.size != (320, 240):
                raise ValueError(f"Неправильний розмір зображення: {path}")
        words[norm(row["reference"])][row["method"]] += 1
    if len(words) != 15 or any(c != {"finger": 5, "stylus": 5} for c in words.values()):
        raise ValueError("Очікували 15 слів × 5 повторів кожним способом")
    return [{**{k: row[k] for k in FIXED_FIELDS}, "prediction": "", "done": ""}
            for row in rows]


def save_progress(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "predictions.csv.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, OUT / "predictions.csv")


def restore_progress(rows):
    path = OUT / "predictions.csv"
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    if len(saved) != len(rows):
        raise ValueError("У predictions.csv інший розмір. Не змішуйте різні запуски.")
    for current, old in zip(rows, saved):
        if any(old.get(k) != current[k] for k in FIXED_FIELDS):
            raise ValueError("Дані змінилися від початку запуску. Не змішуйте результати.")
        if old.get("done") not in ("", "1"):
            raise ValueError(f"Невідомий стан кадру {current['trial_id']}")
        current["prediction"] = old.get("prediction", "")
        current["done"] = old["done"]


def score(rows):
    n = len(rows)
    chars = sum(len(norm(r["reference"])) for r in rows)
    char_edits = sum(int(r["character_edits"]) for r in rows)
    word_edits = sum(int(r["word_edits"]) for r in rows)
    exact = sum(int(r["exact"]) for r in rows)
    return {"n": n, "reference_characters": chars, "character_errors": char_edits,
            "cer": char_edits / chars, "word_errors": word_edits,
            "wer": word_edits / n, "exact": exact, "exact_rate": exact / n}


def percentile(sorted_values, p):
    at = (len(sorted_values) - 1) * p
    low = int(at)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] * (high - at) + sorted_values[high] * (at - low)


def compare(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[norm(row["reference"])].append(row)
    clusters = list(groups.values())
    if not clusters or any(Counter(r["method"] for r in cluster)["finger"] !=
                           Counter(r["method"] for r in cluster)["stylus"] for cluster in clusters):
        raise ValueError("Для парного порівняння потрібно однакову кількість способів на кожне слово")
    def split(sample):
        return (score([r for r in sample if r["method"] == "finger"]),
                score([r for r in sample if r["method"] == "stylus"]))
    finger, stylus = split(rows)
    rng = random.Random(seed)
    draws = {"cer_pp": [], "exact_pp": [], "wer_pp": []}
    for _ in range(10000):
        sample = [row for group in rng.choices(clusters, k=len(clusters)) for row in group]
        a, b = split(sample)
        for key, metric in (("cer_pp", "cer"), ("exact_pp", "exact_rate"), ("wer_pp", "wer")):
            draws[key].append(100 * (b[metric] - a[metric]))
    delta = {}
    for key, metric in (("cer_pp", "cer"), ("exact_pp", "exact_rate"), ("wer_pp", "wer")):
        values = sorted(draws[key])
        delta[key] = 100 * (stylus[metric] - finger[metric])
        delta[key + "_ci95"] = [percentile(values, .025), percentile(values, .975)]
    return {"words": len(clusters), "finger": finger, "stylus": stylus,
            "stylus_minus_finger": delta}


def analyze(rows):
    if any(r["done"] != "1" for r in rows):
        raise ValueError("Спочатку потрібно розпізнати всі 150 кадрів")
    for row in rows:
        reference, prediction = norm(row["reference"]), norm(row["prediction"])
        row["character_edits"] = edit_distance(reference, prediction)
        row["word_edits"] = edit_distance(reference.split(), prediction.split())
        row["exact"] = int(reference == prediction)
    save_progress(rows)
    length_name = lambda word: "short_2_3" if len(word) <= 3 else (
        "medium_4_5" if len(word) <= 5 else "long_6_plus")
    by_length = {name: compare([r for r in rows if length_name(norm(r["reference"])) == name], 20261206 + i)
                 for i, name in enumerate(("short_2_3", "medium_4_5", "long_6_plus"))}
    matched = defaultdict(list)
    for row in rows:
        if row["period"].startswith("new_"):
            matched[(norm(row["reference"]), row["period"])].append(row)
    contemporary = [row for group in matched.values() if len(group) == 2 and
                    {r["method"] for r in group} == {"finger", "stylus"} for row in group]
    if len(contemporary) != 90:
        raise ValueError("Очікували 45 близьких за часом пар палець–стилус")
    result = {
        "experiment": "One writer, one ESP32-S3 TFT, 15 words × 5 repetitions per input method; 150 images",
        "model_snapshot": MODEL_SNAPSHOT,
        "preprocessing": "ImageOps.autocontrast(ImageOps.grayscale(source)), then unchanged trocr_touch.recognize_trocr",
        "normalization": "NFC, trim outer whitespace, casefold; punctuation retained",
        "interval": "Descriptive 95% percentile paired cluster bootstrap of words, 10000 resamples, fixed seed; not a guarantee for other writers/devices",
        "difference_definition": "stylus minus finger, in percentage points; negative CER/WER means fewer stylus errors",
        "primary_all_150": compare(rows, 20261206),
        "by_word_length": by_length,
        "contemporary_pairs_45": compare(contemporary, 20261216),
        "limitations": ["One writer and 15 distinct words; samples from a word are correlated.",
                        "First 30 finger examples were captured earlier and previously examined with OCR.",
                        "Fingers and stylus are balanced overall, but acquisition period is not fully randomized.",
                        "Some long words touch frame edges; no excluded frames or post-hoc label edits.",
                        "No handwriting duration was recorded."],
    }
    (OUT / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (OUT / "per_word.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["word", "length", "finger_cer", "stylus_cer", "finger_exact", "stylus_exact", "n_each"])
        for word in sorted({norm(r["reference"]) for r in rows}):
            subset = [r for r in rows if norm(r["reference"]) == word]
            a = score([r for r in subset if r["method"] == "finger"])
            b = score([r for r in subset if r["method"] == "stylus"])
            writer.writerow([word, len(word), a["cer"], b["cer"], a["exact"], b["exact"], 5])
    def fmt(section, label):
        a, b, d = section["finger"], section["stylus"], section["stylus_minus_finger"]
        return (f"{label}: палець {a['n']} кадрів, CER {a['cer']:.2%}, WER {a['wer']:.2%}, точних {a['exact']}/{a['n']}; "
                f"стилус {b['n']} кадрів, CER {b['cer']:.2%}, WER {b['wer']:.2%}, точних {b['exact']}/{b['n']}.\n"
                f"  Стилус мінус палець: CER {d['cer_pp']:+.2f} в.п. "
                f"(95% описовий інтервал [{d['cer_pp_ci95'][0]:+.2f}; {d['cer_pp_ci95'][1]:+.2f}]); "
                f"точні слова {d['exact_pp']:+.2f} в.п. "
                f"[{d['exact_pp_ci95'][0]:+.2f}; {d['exact_pp_ci95'][1]:+.2f}].")
    report = "\n".join([
        "Палець і стилус: пробне парне дослідження на 150 написах TFT",
        f"TrOCR {MODEL_SNAPSHOT}; однакові модель, налаштування й підготовка для двох способів.",
        "Еталони і кадри зафіксовані до запуску цієї перевірки. Регістр не враховано; розділові знаки враховано.",
        fmt(result["primary_all_150"], "Усі 150"),
        "За довжиною слова:",
        *(fmt(by_length[name], name) for name in ("short_2_3", "medium_4_5", "long_6_plus")),
        fmt(result["contemporary_pairs_45"], "Лише 45 пар, записаних у тих самих блоках"),
        "CER — частка помилок у символах; WER — частка помилок у словах. Вставки можуть підняти їх понад 100%.",
        "Інтервали отримані 10 000 парними повторними вибірками 15 слів; це описова оцінка для одного автора й пристрою.",
        "Перші 30 кадрів пальцем були зроблені раніше та вже переглядалися з OCR; порівняння не повністю випадкове за часом.",
        "Частина довгих слів торкається краю; тривалість написання не вимірювалася. Не узагальнюйте на інших людей без нових даних.",
    ]) + "\n"
    (OUT / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    print("Звіти:", OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze-only", action="store_true", help="Перерахувати звіт зі збережених передбачень без TrOCR")
    args = parser.parse_args()
    rows = verify_dataset()
    OUT.mkdir(parents=True, exist_ok=True)
    restore_progress(rows)
    print("Перевірено 150 еталонів і SHA256 кадрів; палець 75, стилус 75. Плата не потрібна.")
    if not args.analyze_only and any(row["done"] != "1" for row in rows):
        from PIL import Image, ImageOps
        from trocr_touch import find_model_directory, load_trocr, recognize_trocr
        actual = find_model_directory().resolve().name
        if actual != MODEL_SNAPSHOT:
            raise ValueError(f"Виявлено іншу версію TrOCR: {actual}; очікували {MODEL_SNAPSHOT}")
        load_trocr()
        prepared_path = OUT / "prepared_for_trocr.png"
        try:
            for i, row in enumerate(rows, 1):
                if row["done"] == "1":
                    continue
                with Image.open(DATASET / row["image"]) as source:
                    ImageOps.autocontrast(ImageOps.grayscale(source)).save(prepared_path)
                row["prediction"] = str(recognize_trocr(prepared_path))
                row["done"] = "1"
                save_progress(rows)
                print(f"{i}/150 {row['trial_id']} {row['method']}: "
                      f"{row['reference']!r} → {row['prediction']!r}", flush=True)
        finally:
            prepared_path.unlink(missing_ok=True)
    analyze(rows)


if __name__ == "__main__":
    main()
