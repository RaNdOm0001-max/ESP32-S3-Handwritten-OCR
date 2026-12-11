#!/usr/bin/env python3
"""Collect fixed handwritten class-test samples from the ESP32-S3 TFT."""

from __future__ import annotations

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import serial
from PIL import Image

from run_touch_capture import (
    clear_display,
    receive_drawing,
    rgb565_to_image,
    wait_for_capture_request,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
CLASS_TEST_DIR = PROJECT_DIR / "dataset" / "class_test_v2"
MANIFEST_PATH = CLASS_TEST_DIR / "manifest.csv"
UKRAINE_TZ = ZoneInfo("Europe/Kyiv")
FIELDS = (
    "participant",
    "task_number",
    "expected_text",
    "filename",
    "created_at",
    "recognized_text",
    "confidence",
)
TASKS = (
    "Їжа й",
    "ю ш є",
    "1234",
    "5689",
    "1 × 2 = 2",
    "3 ÷ 1 + 1 =",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3", help="COM-порт ESP32-S3")
    parser.add_argument("--baud", type=int, default=921600)
    return parser.parse_args()


def normalize_participant(value: str) -> str:
    value = value.strip()
    if re.fullmatch(r"[0-9]+", value):
        number = int(value)
        if number < 1:
            raise ValueError("Номер учасника має бути додатним.")
        return f"{number:02d}"
    raise ValueError("Очікувався номер учасника.")


def existing_participant_rows() -> list[dict[str, str]]:
    if not MANIFEST_PATH.exists():
        return []
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise RuntimeError(
                "manifest.csv має неправильні колонки; очікується: "
                + ", ".join(FIELDS)
            )
        return list(reader)


def highest_participant_number(rows: list[dict[str, str]]) -> int:
    numbers = []
    for row in rows:
        participant = str(row.get("participant", "")).strip()
        if participant.isdigit():
            numbers.append(int(participant))
    participant_dirs = CLASS_TEST_DIR.glob("participant_*")
    for directory in participant_dirs:
        match = re.fullmatch(r"participant_([0-9]+)", directory.name)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0)


def initialize_manifest() -> None:
    CLASS_TEST_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        existing_participant_rows()
        return
    with MANIFEST_PATH.open("x", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()


def append_manifest(row: dict[str, str]) -> None:
    temporary = MANIFEST_PATH.with_suffix(".csv.tmp")
    rows = existing_participant_rows()
    rows.append(row)
    with temporary.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(MANIFEST_PATH)


def find_next_task(rows: list[dict[str, str]], participant: str) -> int:
    completed = {
        int(row["task_number"])
        for row in rows
        if row["participant"] == participant
        and str(row["task_number"]).isdigit()
    }
    for task_number in range(1, len(TASKS) + 1):
        if task_number not in completed:
            return task_number
    return 7


def ask_participant(rows: list[dict[str, str]], highest: int) -> str:
    while True:
        raw = input(
            "Введіть номер учасника або ім’я: "
        ).strip()
        if not raw:
            print("Номер або ім’я не може бути порожнім.")
            continue
        if raw.isdigit():
            try:
                participant = normalize_participant(raw)
                print(f"Учасник: {participant}")
                return participant
            except ValueError as error:
                print(error)
            continue
        participant = f"{highest + 1:02d}"
        print(f"Ім’я «{raw}» призначено номер учасника: {participant}")
        return participant


def save_png_without_overwrite(image: Image.Image, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"Файл уже існує, перезапис заборонено: {target}")
    with target.open("xb") as stream:
        image.save(stream, format="PNG")


def main() -> None:
    arguments = parse_arguments()
    initialize_manifest()
    rows = existing_participant_rows()
    highest = highest_participant_number(rows)

    print("Збір класового тесту для ESP32-S3.")
    print("Кожне завдання: напишіть текст, натисніть кнопку OCR і зачекайте передачі.")

    try:
        with serial.Serial(
            arguments.port,
            arguments.baud,
            timeout=1,
            write_timeout=15,
        ) as connection:
            import time
            time.sleep(2)

            while True:
                rows = existing_participant_rows()
                highest = highest_participant_number(rows)
                participant = ask_participant(rows, highest)
                participant_dir = CLASS_TEST_DIR / f"participant_{participant}"
                participant_dir.mkdir(parents=True, exist_ok=True)

                task_number = find_next_task(rows, participant)
                if task_number == 7:
                    print(f"Учасник {participant} уже завершив усі 6 завдань.")
                else:
                    print(f"Розпочато збір для учасника {participant}.")

                while task_number <= len(TASKS):
                    expected_text = TASKS[task_number - 1]
                    print("=" * 64)
                    print(
                        f"Завдання {task_number}/6 для учасника {participant}: "
                        f"зараз пишіть: {expected_text}"
                    )
                    print("Перед початком завдання очистіть екран на платі.")
                    wait_for_capture_request(connection)

                    try:
                        width, height, raw = receive_drawing(connection)
                        image = rgb565_to_image(raw, width, height)
                        print(f"Отримано зображення {width}x{height}.")
                        choice = input(
                            "Enter=зберегти, R=повторити, Q=вийти із цього учасника: "
                        ).strip().lower()

                        if choice == "q":
                            clear_display(connection)
                            print("Збір для цього учасника зупинено.")
                            break
                        if choice == "r":
                            clear_display(connection)
                            print("Повторіть напис; файл попередньої спроби не збережено.")
                            print("Очистіть екран і напишіть напис ще раз.")
                            continue

                        now = datetime.now(UKRAINE_TZ)
                        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
                        filename = (
                            f"test_{timestamp}_p{participant}_{task_number:02d}.png"
                        )
                        target = participant_dir / filename

                        try:
                            save_png_without_overwrite(image, target)
                        except FileExistsError as error:
                            print(error)
                            print("Спробу не збережено: зачекайте нову секунду або виходьте.")
                            clear_display(connection)
                            continue

                        row = {
                            "participant": participant,
                            "task_number": str(task_number),
                            "expected_text": expected_text,
                            "filename": filename,
                            "created_at": now.isoformat(timespec="seconds"),
                            "recognized_text": "",
                            "confidence": "",
                        }
                        try:
                            append_manifest(row)
                        except Exception:
                            target.unlink(missing_ok=True)
                            raise

                        rows = existing_participant_rows()
                        print(f"Файл успішно збережено: {target}")
                        response = clear_display(connection)
                        print("ESP32: " + (response or "екран очищено"))

                        task_number += 1
                        if task_number > len(TASKS):
                            print(
                                f"Учасник {participant} завершив усі 6 завдань."
                            )
                        else:
                            print("Очистіть екран перед наступним завданням.")
                    except Exception as error:
                        print("Помилка отримання або збереження:", error)
                        try:
                            clear_display(connection)
                        except Exception:
                            pass

                if task_number <= len(TASKS):
                    continue_answer = input(
                        "Перейти до наступного учасника? (Enter=так, Q=зупинити): "
                    ).strip().lower()
                else:
                    continue_answer = input(
                        "Усі завдання завершено. Перейти до наступного учасника? "
                        "(Enter=так, Q=зупинити): "
                    ).strip().lower()
                if continue_answer == "q":
                    break

    except KeyboardInterrupt:
        print("\nЗбір зупинено користувачем.")
    except serial.SerialException as error:
        print(f"Помилка підключення до {arguments.port}: {error}")
        raise SystemExit(1)

    print("Manifest:", MANIFEST_PATH)


if __name__ == "__main__":
    main()
