#!/usr/bin/env python3
"""Collect a labelled handwritten-math dataset from the ESP32-S3 display.

This is intentionally separate from ``run_touch_capture.py``: it never runs OCR
and never uses a model prediction as a label.  The target expression is known
before capture and is saved as the ground-truth TXT/CSV label after confirmation.
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import serial
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_DIR / "dataset" / "touch_math"
PREVIEW_PATH = PROJECT_DIR / "results" / "touch_math_preview.png"


def read_exact(connection, length):
    data = bytearray()
    deadline = time.monotonic() + 20
    while len(data) < length:
        chunk = connection.read(length - len(data))
        if chunk:
            data.extend(chunk)
            deadline = time.monotonic() + 20
        elif time.monotonic() > deadline:
            raise TimeoutError(
                f"Отримано {len(data)} із {length} байтів."
            )
    return bytes(data)


def rgb565_to_image(raw_frame, width, height):
    expected_length = width * height * 2
    if len(raw_frame) != expected_length:
        raise ValueError(
            f"Неправильний розмір RGB565: "
            f"{len(raw_frame)} замість {expected_length}."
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
        raise RuntimeError(
            f"ESP32 не підтвердила зображення: {response}"
        )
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
            ["code", "-r", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except FileNotFoundError:
        return False


def build_default_prompts(repetitions):
    """Build balanced contextual equations for the selected math alphabet."""
    prompts = []
    for index in range(repetitions):
        a = 2 + (index * 3) % 17
        b = 2 + (index * 5) % 9
        low = index % 8
        middle = low + 2 + index % 3
        high = middle + 2 + index % 4
        root = 2 + index % 11
        square = root * root
        percent = 5 * (1 + index % 19)
        angle = [30, 45, 60, 90, 120, 180, 270, 360][index % 8]
        approximate = f"{a / b:.2f}".replace(".", ",")

        prompts.extend(
            [
                f"{a}+{b}={a + b}",
                f"{a + b}-{b}={a}",
                f"{a}×{b}={a * b}",
                f"{a * b}÷{b}={a}",
                f"{a}·{b}={a * b}",
                f"{a * b}/{b}={a}",
                f"{low}<{middle}≤{high}",
                f"{high}>{middle}≥{low}",
                f"{a}≠{b}",
                f"{a}/{b}≈{approximate}",
                f"{percent}%",
                f"{angle}°",
                f"√{square}={root}",
                f"({a}+{b})×2={(a + b) * 2}",
                f"[{a * b}+{b}]÷{b}={a + 1}",
            ]
        )

    # Avoid collecting one operator in a long uninterrupted block.
    random.Random(20261125).shuffle(prompts)
    return prompts


def read_external_prompts(path):
    prompts = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            prompts.append(line)
    if not prompts:
        raise RuntimeError(f"У файлі немає виразів: {path}")
    return prompts


def next_image_number(images_dir):
    largest = 0
    for path in images_dir.glob("math_*.png"):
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
    image,
    target,
    prompt_index,
    image_number,
    dataset_dir,
    source,
    session,
):
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    manifest_path = dataset_dir / "manifest.csv"
    stem = f"math_{image_number:06d}"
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


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--writer", default="writer1")
    parser.add_argument(
        "--session",
        default=time.strftime("%Y%m%d_%H%M%S"),
        help="Окремий код для кожного сеансу/людини.",
    )
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Скільки прикладів зібрати за цей запуск; 0 = до кінця.",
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
        prompts = build_default_prompts(arguments.repetitions)

    source = f"touch_math_{arguments.writer}"
    start_index = resume_prompt_index(
        manifest_path, source, arguments.session
    )
    remaining = prompts[start_index:]
    if arguments.limit > 0:
        remaining = remaining[: arguments.limit]

    if not remaining:
        print("Для цього сеансу всі вирази вже зібрано.")
        return

    image_number = next_image_number(images_dir)
    saved = 0
    print("Датасет:", dataset_dir)
    print("Автор:", arguments.writer)
    print("Сеанс:", arguments.session)
    print("Виразів у цьому запуску:", len(remaining))
    print("Команди після захоплення: Enter=зберегти, R=повторити, S=пропустити, Q=вийти")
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
                        open_in_vscode(PREVIEW_PATH)
                    print(f"Отримано {width}x{height}. Мітка: {target}")
                    choice = input(
                        "Enter=зберегти, R=повторити, S=пропустити, Q=вийти: "
                    ).strip().lower()

                    if choice == "q":
                        clear_display(connection)
                        break
                    if choice == "r":
                        clear_display(connection)
                        print("Повторюємо той самий вираз.\n")
                        continue
                    if choice == "s":
                        clear_display(connection)
                        print("Приклад пропущено.\n")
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

    print()
    print("За цей запуск збережено:", saved)
    print("Manifest:", manifest_path)
    print("Наступний запуск із тим самим --session продовжить збір.")


if __name__ == "__main__":
    main()
