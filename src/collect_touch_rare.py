#!/usr/bin/env python3
"""Collect labelled TFT handwriting for rare Ukrainian uppercase letters.

The target text is known before capture, so model predictions are never used
as labels.  The dataset keeps writer/session metadata for leakage-safe splits.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import serial
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_DIR / "dataset" / "touch_rare_uppercase"
PREVIEW_PATH = PROJECT_DIR / "results" / "touch_rare_preview.png"
TARGETS = "ҐИЙЬЮ"
TARGET_GOAL = 100

WORD_BANKS = {
    "Ґ": [
        "ҐАНОК", "ҐРУНТ", "ҐУДЗИК", "ҐЕДЗЬ", "ҐАВА",
        "ҐРАТИ", "ҐАЗДА", "АҐРУС", "ҐНІТ", "ҐЕҐАТИ",
    ],
    "И": [
        "КНИГА", "МИР", "СИН", "НИВА", "ЖИТИ",
        "ПИСАТИ", "ЛИСТ", "РИБА", "ЗИМА", "ТИША",
    ],
    "Й": [
        "ЙОД", "ЙОГО", "КРАЙ", "ГАЙ", "МУЗЕЙ",
        "ГЕРОЙ", "ЧАЙ", "ЗНАЙ", "МРІЙ", "РІЙ",
    ],
    "Ь": [
        "СІЛЬ", "БІЛЬ", "ДЕНЬ", "КІНЬ", "ТЮЛЬ",
        "ОЛЕНЬ", "КАМІНЬ", "ПЕНЬ", "ВОГОНЬ", "УЧЕНЬ",
    ],
    "Ю": [
        "ЮНИЙ", "ЮНІСТЬ", "ЮРІЙ", "ЮЛІЯ", "ЮНАК",
        "ЮРИСТ", "ЮРТА", "ЮВІЛЕЙ", "ЮШКА", "ЮМОР",
    ],
}


def read_exact(connection, length):
    data = bytearray()
    deadline = time.monotonic() + 20
    while len(data) < length:
        chunk = connection.read(length - len(data))
        if chunk:
            data.extend(chunk)
            deadline = time.monotonic() + 20
        elif time.monotonic() > deadline:
            raise TimeoutError(f"Отримано {len(data)} із {length} байтів.")
    return bytes(data)


def rgb565_to_image(raw_frame, width, height):
    expected_length = width * height * 2
    if len(raw_frame) != expected_length:
        raise ValueError(
            f"Неправильний розмір RGB565: {len(raw_frame)} "
            f"замість {expected_length}."
        )
    pixels = np.frombuffer(raw_frame, dtype=">u2").reshape(height, width)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, :, 0] = ((pixels >> 11) & 0x1F) * 255 // 31
    rgb[:, :, 1] = ((pixels >> 5) & 0x3F) * 255 // 63
    rgb[:, :, 2] = (pixels & 0x1F) * 255 // 31
    return Image.fromarray(rgb)


def wait_for_capture_request(connection):
    while True:
        message = connection.readline().decode(
            "ascii", errors="replace"
        ).strip()
        if not message:
            continue
        print("ESP32:", message)
        if message in {"OCR_REQUEST", "CAPTURE_REQUEST"}:
            return


def receive_drawing(connection):
    connection.write(b"DRAWING\n")
    connection.flush()
    deadline = time.monotonic() + 10
    while True:
        header = connection.readline().decode(
            "ascii", errors="replace"
        ).strip()
        if header.startswith("DRAW:"):
            break
        if header:
            print("ESP32:", header)
        if time.monotonic() > deadline:
            raise TimeoutError("ESP32 не надіслала зображення.")

    parts = header.split(":")
    if len(parts) != 4:
        raise RuntimeError(f"Неправильний заголовок: {header}")

    width = int(parts[1])
    height = int(parts[2])
    length = int(parts[3])
    raw_drawing = read_exact(connection, length)
    response = connection.readline().decode(
        "ascii", errors="replace"
    ).strip()
    if response != "DRAW_OK":
        raise RuntimeError(f"ESP32 не підтвердила зображення: {response}")
    return width, height, raw_drawing


def clear_display(connection):
    connection.write(b"CANCEL\n")
    connection.flush()
    return connection.readline().decode(
        "ascii", errors="replace"
    ).strip()


def open_in_vscode(path):
    try:
        subprocess.Popen(
            ["code", "--reuse-window", "--goto", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except FileNotFoundError:
        pass

    if os.name == "nt":
        try:
            os.startfile(str(path))
            return True
        except OSError:
            pass
    return False


def build_default_prompts():
    """Create one-word prompts until every target gets 100 examples."""
    prompts = []
    for symbol in TARGETS:
        words = WORD_BANKS[symbol]
        for index in range(TARGET_GOAL):
            prompts.append(words[index % len(words)])

    random.Random(20261125).shuffle(prompts)
    return prompts


def read_external_prompts(path):
    prompts = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            prompts.append(line)
    if not prompts:
        raise RuntimeError(f"У файлі немає завдань: {path}")
    return prompts


def next_image_number(images_dir):
    largest = 0
    for path in images_dir.glob("rare_*.png"):
        try:
            largest = max(largest, int(path.stem.split("_")[-1]))
        except ValueError:
            continue
    return largest + 1


def resume_prompt_index(manifest_path, source, session):
    if not manifest_path.exists():
        return 0
    largest = -1
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row.get("source") != source or row.get("page") != session:
                continue
            try:
                largest = max(largest, int(row.get("region", "-1")))
            except ValueError:
                continue
    return largest + 1


def append_manifest(manifest_path, row):
    fieldnames = ["image", "label", "text", "source", "page", "region"]
    write_header = not manifest_path.exists() or manifest_path.stat().st_size == 0
    with manifest_path.open("a", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_example(
    image, target, prompt_index, image_number, dataset_dir, source, session
):
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    manifest_path = dataset_dir / "manifest.csv"
    stem = f"rare_{image_number:06d}"
    image_path = images_dir / f"{stem}.png"
    label_path = labels_dir / f"{stem}.txt"

    image.save(image_path)
    label_path.write_text(target, encoding="utf-8")
    append_manifest(
        manifest_path,
        {
            "image": f"images/{image_path.name}",
            "label": f"labels/{label_path.name}",
            "text": target,
            "source": source,
            "page": session,
            "region": prompt_index,
        },
    )
    return image_path, label_path


def dataset_target_counts(labels_dir):
    counts = Counter()
    for path in labels_dir.glob("*.txt"):
        counts.update(path.read_text(encoding="utf-8-sig"))
    return counts


def print_target_counts(labels_dir):
    counts = dataset_target_counts(labels_dir)
    print("\nЗІБРАНО В ЦЬОМУ TFT-ДАТАСЕТІ:")
    print("Символ | Входжень | До цілі")
    for symbol in TARGETS:
        amount = counts[symbol]
        print(repr(symbol), amount, max(0, TARGET_GOAL - amount))


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--writer", required=True)
    parser.add_argument(
        "--session",
        default=time.strftime("%Y%m%d_%H%M%S"),
        help="Окремий код для кожного сеансу/людини.",
    )
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Скільки прикладів зібрати зараз; 0 = до кінця.",
    )
    parser.add_argument("--no-preview", action="store_true")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    dataset_dir = arguments.dataset
    if not dataset_dir.is_absolute():
        dataset_dir = PROJECT_DIR / dataset_dir
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    manifest_path = dataset_dir / "manifest.csv"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)

    if arguments.prompts:
        prompt_path = arguments.prompts
        if not prompt_path.is_absolute():
            prompt_path = PROJECT_DIR / prompt_path
        prompts = read_external_prompts(prompt_path)
    else:
        prompts = build_default_prompts()

    source = f"touch_rare_{arguments.writer}"
    start_index = resume_prompt_index(manifest_path, source, arguments.session)
    remaining = prompts[start_index:]
    if arguments.limit > 0:
        remaining = remaining[: arguments.limit]

    if not remaining:
        print("Для цього сеансу всі завдання вже зібрано.")
        print_target_counts(labels_dir)
        return

    image_number = next_image_number(images_dir)
    saved = 0
    print("Датасет:", dataset_dir)
    print("Автор:", arguments.writer)
    print("Сеанс:", arguments.session)
    print("Завдань у цьому запуску:", len(remaining))
    print("Повний набір:", len(prompts))
    print("Пишіть одне слово ВЕЛИКИМИ літерами.")
    print("Enter=зберегти, R=повторити, S=пропустити, Q=вийти")
    print_target_counts(labels_dir)
    print()

    with serial.Serial(
        arguments.port,
        arguments.baud,
        timeout=1,
        write_timeout=15,
    ) as connection:
        time.sleep(2)
        try:
            offset = 0
            while offset < len(remaining):
                prompt_index = start_index + offset
                target = remaining[offset]
                print("=" * 64)
                print(
                    f"Приклад {prompt_index + 1}/{len(prompts)}. "
                    f"Напишіть на TFT:  {target}"
                )
                print("Потім натисніть зелену кнопку.")
                wait_for_capture_request(connection)

                try:
                    width, height, raw = receive_drawing(connection)
                    image = rgb565_to_image(raw, width, height)
                    image.save(PREVIEW_PATH)
                    if not arguments.no_preview:
                        if not open_in_vscode(PREVIEW_PATH):
                            print(
                                "Не вдалося автоматично відкрити прев’ю: ",
                                PREVIEW_PATH,
                            )
                    print(f"Отримано {width}x{height}. Мітка: {target}")
                    while True:
                        choice = input(
                            "Enter=зберегти, R=повторити, "
                            "S=пропустити, Q=вийти: "
                        ).strip().lower()
                        if choice in {"", "r", "s", "q"}:
                            break
                        print(
                            "Невідома команда. Натисніть тільки "
                            "Enter, R, S або Q."
                        )

                    if choice == "q":
                        clear_display(connection)
                        break
                    if choice == "r":
                        clear_display(connection)
                        print("Повторюємо те саме завдання.\n")
                        continue
                    if choice == "s":
                        clear_display(connection)
                        print("Завдання пропущено.\n")
                        offset += 1
                        continue

                    image_path, label_path = save_example(
                        image,
                        target,
                        prompt_index,
                        image_number,
                        dataset_dir,
                        source,
                        arguments.session,
                    )
                    image_number += 1
                    saved += 1
                    offset += 1
                    print("Збережено:", image_path)
                    print("Мітка:", label_path)
                    response = clear_display(connection)
                    print("ESP32:", response or "поле очищено")
                    print()
                except Exception as error:
                    print("Помилка отримання:", error)
                    try:
                        clear_display(connection)
                    except Exception:
                        pass
        except KeyboardInterrupt:
            print("\nЗбір зупинено користувачем.")

    print("\nЗа цей запуск збережено:", saved)
    print("Manifest:", manifest_path)
    print_target_counts(labels_dir)
    print("Той самий --session продовжить збір із наступного завдання.")


if __name__ == "__main__":
    main()
