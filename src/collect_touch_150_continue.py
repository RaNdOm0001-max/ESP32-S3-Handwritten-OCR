"""Continue the 15-word finger/stylus TFT study from 30 verified finger captures.

Import the existing 30; collect 45 more finger and 75 stylus frames.
No OCR model is imported or run during collection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT / "dataset" / "tft_holdout_30"
DATASET = PROJECT / "dataset" / "touch_input_150"
HISTORY = PROJECT / "results" / "touch_capture" / "history"
FIELDS = ("trial_id", "reference", "method", "repetition", "period",
          "image", "sha256", "history_image")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_rows():
    expected_path = SOURCE / "expected_dataset.json"
    if not expected_path.is_file():
        raise FileNotFoundError(
            f"Не знайдено {expected_path}. Спочатку встановіть TFT_holdout_30_eval.zip."
        )
    expected = json.loads(expected_path.read_text(encoding="utf-8"))["records"]
    with (SOURCE / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        old = list(csv.DictReader(stream))
    if len(old) != 30 or len(expected) != 30:
        raise ValueError("Початковий набір повинен містити 30 перевірених написів.")
    seen = Counter()
    result = []
    for i, item in enumerate(old, 1):
        trial = f"T{i:03d}"
        fixed = expected[trial]
        if item["trial_id"] != trial or any(item[k] != fixed[k]
                                             for k in ("reference", "method", "image")):
            raise ValueError(f"Змінено підпис перевіреного кадру {trial}")
        source_image = SOURCE / item["image"]
        if not source_image.is_file() or sha256(source_image) != fixed["sha256"]:
            raise ValueError(f"Кадр {trial} відсутній або змінений")
        if item["method"] != "finger":
            raise ValueError(f"Очікували початкове введення пальцем: {trial}")
        word = item["reference"]
        seen[word] += 1
        result.append({"trial_id": trial, "reference": word, "method": "finger",
                       "repetition": str(seen[word]), "period": f"initial_{seen[word]}",
                       "image": f"images/{trial}.png", "sha256": fixed["sha256"],
                       "history_image": item["history_image"]})
    if len(seen) != 15 or any(n != 2 for n in seen.values()):
        raise ValueError("У початкових 30 кадрах має бути 15 слів по 2 рази")
    return result


def plan(initial):
    words = sorted({row["reference"] for row in initial})
    rng = random.Random(20261206)
    next_finger = Counter({word: 2 for word in words})
    next_stylus = Counter()
    result = [dict(row) for row in initial]
    for block in range(5):
        shuffled = list(words)
        rng.shuffle(shuffled)
        for word in shuffled:
            word_index = words.index(word)
            # 3 of 5 later blocks have a finger/stylus pair for each word.
            finger_here = block in {(word_index + j) % 5 for j in range(3)}
            methods = ["stylus", "finger"] if finger_here and (block + word_index) % 2 else (
                ["finger", "stylus"] if finger_here else ["stylus"]
            )
            for method in methods:
                if method == "finger":
                    next_finger[word] += 1
                    repetition = next_finger[word]
                else:
                    next_stylus[word] += 1
                    repetition = next_stylus[word]
                trial = f"T{len(result) + 1:03d}"
                result.append({"trial_id": trial, "reference": word,
                               "method": method, "repetition": str(repetition),
                               "period": f"new_{block + 1}", "image": f"images/{trial}.png",
                               "sha256": "", "history_image": ""})
    assert len(result) == 150
    assert all(next_finger[w] == next_stylus[w] == 5 for w in words)
    assert sum(row["method"] == "finger" for row in result) == 75
    return result


def write_rows(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Невідомі стовпці manifest.csv")
        return list(reader)


def initialize_or_resume():
    initial = source_rows()
    schedule = plan(initial)
    images = DATASET / "images"
    images.mkdir(parents=True, exist_ok=True)
    HISTORY.mkdir(parents=True, exist_ok=True)
    manifest = DATASET / "manifest.csv"
    plan_path = DATASET / "plan.json"
    public_plan = [{k: row[k] for k in ("trial_id", "reference", "method",
                                      "repetition", "period", "image")}
                   for row in schedule]
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != public_plan:
            raise ValueError("План уже зібраного набору відрізняється від скрипта")
    else:
        plan_path.write_text(json.dumps(public_plan, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    for row in initial:
        target = DATASET / row["image"]
        source = SOURCE / row["image"]
        if target.exists():
            if sha256(target) != row["sha256"]:
                raise ValueError(f"Змінено початковий кадр {target}")
        else:
            shutil.copy2(source, target)
    if manifest.exists():
        rows = read_rows(manifest)
    else:
        rows = initial
        write_rows(manifest, rows)
    if not 30 <= len(rows) <= 150:
        raise ValueError("Неправильна кількість рядків у manifest.csv")
    for i, row in enumerate(rows):
        fixed = schedule[i]
        keys = ("trial_id", "reference", "method", "repetition", "period", "image")
        if any(row[k] != fixed[k] for k in keys):
            raise ValueError(f"Пошкоджено порядок або еталон {fixed['trial_id']}")
        file = DATASET / row["image"]
        if not file.is_file() or sha256(file) != row["sha256"]:
            raise ValueError(f"Кадр зник або змінився: {file}")
    registered = {Path(row["image"]).name for row in rows}
    orphaned = {p.name for p in images.glob("T*.png")} - registered
    if orphaned:
        raise ValueError(f"Є кадри без підпису в CSV: {sorted(orphaned)}")
    return schedule, rows, manifest


def unique_history_path():
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = HISTORY / f"{stamp}_drawing.png"
    n = 1
    while path.exists():
        path = HISTORY / f"{stamp}_{n}_drawing.png"
        n += 1
    return path


def summary(rows):
    counts = Counter(row["method"] for row in rows)
    print(f"Збережено {len(rows)}/150: пальцем {counts['finger']}/75; "
          f"стилусом {counts['stylus']}/75.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--status", action="store_true", help="Лише показати прогрес, без COM3")
    parser.add_argument("--redo-last", action="store_true",
                        help="ОДИН раз вилучити останній НОВИЙ кадр і повторити його")
    args = parser.parse_args()
    schedule, rows, manifest = initialize_or_resume()
    summary(rows)
    if args.redo_last:
        if len(rows) <= 30:
            parser.error("Початкові 30 не можна вилучати тут; нових кадрів ще немає")
        last = rows.pop()
        write_rows(manifest, rows)
        (DATASET / last["image"]).unlink()
        print(f"Вилучено {last['trial_id']}; повторіть «{last['reference']}».")
    if args.status or len(rows) == 150:
        if len(rows) == 150:
            print("Готово: 150/150. OCR запускаємо тільки після перевірки підписів.")
        return

    try:
        import serial
        from run_touch_capture import (clear_display, receive_drawing,
                                       rgb565_to_image, wait_for_capture_request)
    except ImportError as error:
        parser.error(f"Потрібні встановлені pyserial/Pillow/numpy: {error}")
    print("Натиснення OCR на платі тут ЛИШЕ ЗБЕРІГАЄ кадр; модель не запускається.")
    print("Перевірте слово й спосіб введення ПЕРЕД натисненням кнопки.")
    print("Зупинка: Ctrl+C. Та сама команда відновить наступний номер.")
    failures = 0
    try:
        while len(rows) < 150:
            try:
                with serial.Serial(args.port, args.baud, timeout=1, write_timeout=15) as connection:
                    time.sleep(2)
                    while len(rows) < 150:
                        fixed = schedule[len(rows)]
                        method = "ПАЛЬЦЕМ" if fixed["method"] == "finger" else "СТИЛУСОМ"
                        print(f"\n{fixed['trial_id']} / 150. Напишіть «{fixed['reference']}» "
                              f"{method} (повтор {fixed['repetition']}/5).", flush=True)
                        wait_for_capture_request(connection)
                        try:
                            width, height, raw = receive_drawing(connection)
                            if (width, height) != (320, 240):
                                raise ValueError(f"Несподіваний розмір: {width}x{height}")
                            image = rgb565_to_image(raw, width, height)
                            history = unique_history_path()
                            image.save(history)
                            target = DATASET / fixed["image"]
                            shutil.copy2(history, target)
                            row = dict(fixed)
                            row["sha256"] = sha256(target)
                            row["history_image"] = str(history.relative_to(PROJECT)).replace("\\", "/")
                            rows.append(row)
                            write_rows(manifest, rows)
                            failures = 0
                            print(f"Збережено {len(rows)}/150: {target} — {fixed['reference']} "
                                  f"({fixed['method']})", flush=True)
                        finally:
                            try:
                                print("ESP32:", clear_display(connection), flush=True)
                            except serial.SerialException as error:
                                print("Плата втратила зв’язок після збереження:", error)
            except serial.SerialException as error:
                failures += 1
                if failures > 3:
                    print("COM-порт недоступний:", error)
                    summary(rows)
                    print("Перевірте кабель і закрийте інші програми з COM3. "
                          "Запустіть ту саму команду для продовження.")
                    return
                print(f"Втрачено зв’язок: {error}. Повторне підключення {failures}/3 через 3 с.")
                print("Коли завдання знову з’явиться, напишіть його ще раз.")
                time.sleep(3)
    except KeyboardInterrupt:
        print("\nЗбір зупинено; усі попередні кадри збережені.")
        summary(rows)
        return
    summary(rows)
    print("Збір завершено. Перш ніж запускати TrOCR, перевіримо всі підписи.")


if __name__ == "__main__":
    main()
