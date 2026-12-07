"""Capture 30 labeled ESP32-S3 TFT frames without loading any OCR model.

The board's OCR button is used only to request an RGB565 frame. All 30
references are fixed before the capture begins and kept out of training.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "dataset" / "tft_holdout_30"
HISTORY = PROJECT / "results" / "touch_capture" / "history"
WORDS = (
    "дім", "кіт", "чай", "сад", "ніч",                 # 3 літери
    "вода", "зима", "книга", "екран", "море",          # 4–5 літер
    "машина", "дорога", "яблуко", "малюнок", "олівець", # 6–7 літер
)
FIELDS = ("trial_id", "reference", "method", "image", "history_image")


def schedule():
    """Two rounds of 15 words, with a fixed mixed order in each round."""
    rng = random.Random(20261205)
    result = []
    for _ in range(2):
        words = list(WORDS)
        rng.shuffle(words)
        result.extend(words)
    return result


def saved_rows(path: Path, words: list[str], method: str):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Незнайомий формат: {path}")
        rows = list(reader)
    if len(rows) > len(words):
        raise ValueError("CSV містить більше ніж 30 кадрів.")
    for i, row in enumerate(rows):
        if (row["trial_id"] != f"T{i + 1:03d}"
                or row["reference"] != words[i]
                or row["method"] != method):
            raise ValueError(f"Сеанс/спосіб введення не збігається: рядок {i+1}")
        image = DATASET / row["image"]
        if not image.is_file():
            raise FileNotFoundError(image)
    return rows


def write_rows(path: Path, rows: list[dict[str, str]]):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def unique_history_path():
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = HISTORY / f"{stamp}_drawing.png"
    n = 1
    while path.exists():
        path = HISTORY / f"{stamp}_{n}_drawing.png"
        n += 1
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--method", choices=("finger", "stylus"), default="finger",
                        help="Спосіб введення для ВСІХ 30 написів (типово: finger).")
    parser.add_argument("--redo-last", action="store_true",
                        help="ОДИН раз вилучити останній кадр із набору й повторити його слово.")
    args = parser.parse_args()
    try:
        import serial
        from run_touch_capture import (clear_display, receive_drawing,
                                       rgb565_to_image, wait_for_capture_request)
    except ImportError as error:
        parser.error(f"Потрібен встановлений проєкт із pyserial/Pillow/numpy: {error}")

    words = schedule()
    images = DATASET / "images"
    images.mkdir(parents=True, exist_ok=True)
    HISTORY.mkdir(parents=True, exist_ok=True)
    manifest = DATASET / "manifest.csv"
    rows = saved_rows(manifest, words, args.method)
    if args.redo_last:
        if not rows:
            raise ValueError("У наборі ще немає кадрів для повторення.")
        last = rows.pop()
        write_rows(manifest, rows)
        (DATASET / last["image"]).unlink()
        print(f"Вилучено неправильний кадр {last['trial_id']} з набору. "
              f"Повторіть «{last['reference']}». Копію в history залишено як архів.")
    # Never silently replace a PNG whose label was not committed in the CSV.
    registered = {Path(row["image"]).name for row in rows}
    unregistered = {p.name for p in images.glob("T*.png")} - registered
    if unregistered:
        raise RuntimeError(f"Невнесені до CSV PNG у {images}: {sorted(unregistered)}")
    if len(rows) == 30:
        print("Усі 30 кадрів уже зібрано:", manifest)
        return

    print("Збір БЕЗ OCR, модель не завантажується.")
    print("Метод:", args.method, "| продовжуємо з", len(rows)+1, "із 30")
    print("Кадри:", images)
    print("Копії:", HISTORY)
    print("Після кожного слова натисніть кнопку OCR НА ПЛАТІ: вона тільки передає PNG.")
    print("Зупинити й пізніше відновити: Ctrl+C та та сама команда.")

    failures = 0
    try:
        while len(rows) < len(words):
            try:
                with serial.Serial(args.port, args.baud, timeout=1, write_timeout=15) as connection:
                    time.sleep(2)
                    while len(rows) < len(words):
                        i = len(rows)
                        word = words[i]
                        print(f"\n{i+1}/30. Напишіть «{word}» і натисніть кнопку OCR на платі.", flush=True)
                        wait_for_capture_request(connection)
                        try:
                            width, height, raw = receive_drawing(connection)
                            if (width, height) != (320, 240):
                                raise ValueError(f"Несподіваний розмір кадру: {width}x{height}")
                            image = rgb565_to_image(raw, width, height)
                            history = unique_history_path()
                            image.save(history)
                            target = images / f"T{i+1:03d}.png"
                            shutil.copy2(history, target)
                            rows.append({"trial_id": f"T{i+1:03d}", "reference": word,
                                         "method": args.method, "image": f"images/{target.name}",
                                         "history_image": str(history.relative_to(PROJECT)).replace("\\", "/")})
                            write_rows(manifest, rows)
                            failures = 0
                            print(f"Збережено {len(rows)}/30: {target} ({word})", flush=True)
                        finally:
                            try:
                                print("ESP32:", clear_display(connection), flush=True)
                            except serial.SerialException as error:
                                print("Зв’язок із платою перервався після збереження:", error, flush=True)
            except serial.SerialException as error:
                failures += 1
                if failures > 3:
                    print(f"\nCOM-порт недоступний: {error}")
                    print(f"Збережено {len(rows)}/30. Перевірте кабель, порт і закрийте інші програми з COM3.")
                    print("Повторіть ту саму команду, щоб продовжити з наступного слова.")
                    return
                print(f"\nВтрачено зв’язок: {error}")
                print(f"Уже збережено {len(rows)}/30. Перепідключення {failures}/3 через 3 секунди.")
                print("Коли з’явиться завдання з тим самим номером, напишіть слово ще раз.")
                time.sleep(3)
    except KeyboardInterrupt:
        print(f"\nЗупинено. Уже збережено {len(rows)}/30; повторний запуск продовжить збір.")
        return
    print("\nГотово: 30/30. Не тренуйте модель на цих кадрах.")
    print("Надішліть manifest.csv і PNG для перевірки написів перед OCR:", DATASET)


if __name__ == "__main__":
    main()
