import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results" / "touch_capture"
HISTORY_DIR = RESULTS_DIR / "history"
LATEST_IMAGE_PATH = RESULTS_DIR / "latest.png"
MAX_WIDTH = 1024
MAX_HEIGHT = 1024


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

    pixels = np.frombuffer(
        raw_frame,
        dtype=">u2",
    ).reshape(height, width)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, :, 0] = ((pixels >> 11) & 0x1F) * 255 // 31
    rgb[:, :, 1] = ((pixels >> 5) & 0x3F) * 255 // 63
    rgb[:, :, 2] = (pixels & 0x1F) * 255 // 31
    return Image.fromarray(rgb)


def wait_for_capture_request(connection, stop_event=None):
    print("Напишіть або намалюйте щось на дисплеї.")
    print("Натисніть кнопку OCR на платі, щоб передати зображення на комп'ютер.")

    while True:
        if stop_event is not None and stop_event.is_set():
            return False
        message = connection.readline().decode(
            "ascii",
            errors="replace",
        ).strip()

        if not message:
            continue

        print("ESP32:", message)

        if message in {"OCR_REQUEST", "CAPTURE_REQUEST"}:
            return True


def receive_drawing(connection):
    connection.write(b"DRAWING\n")
    connection.flush()
    deadline = time.monotonic() + 10

    while True:
        header = connection.readline().decode(
            "ascii",
            errors="replace",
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
    if not (0 < width <= MAX_WIDTH and 0 < height <= MAX_HEIGHT):
        raise ValueError(f"Неприпустимі розміри зображення: {width}x{height}")
    if length != width * height * 2:
        raise ValueError(f"Неправильна довжина кадру: {length} для {width}x{height}")
    raw_drawing = read_exact(connection, length)
    response = connection.readline().decode(
        "ascii",
        errors="replace",
    ).strip()

    if response != "DRAW_OK":
        raise RuntimeError(
            f"ESP32 не підтвердила зображення: {response}"
        )

    return width, height, raw_drawing


def open_in_vscode(image_path):
    try:
        subprocess.Popen(
            ["code", "-r", str(image_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except FileNotFoundError:
        return False


def clear_display(connection):
    connection.write(b"CANCEL\n")
    connection.flush()
    return connection.readline().decode(
        "ascii",
        errors="replace",
    ).strip()


def capture_once(connection, open_preview, show_viewer=True):
    released = False
    capture = None
    try:
        width, height, raw_drawing = receive_drawing(connection)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        history_path = HISTORY_DIR / f"{timestamp}_drawing.png"
        suffix = 1
        while history_path.exists():
            history_path = HISTORY_DIR / f"{timestamp}_{suffix}_drawing.png"
            suffix += 1
        image = rgb565_to_image(raw_drawing, width, height)
        image.save(history_path)
        temporary_path = RESULTS_DIR / "latest.tmp.png"
        try:
            image.save(temporary_path)
            os.replace(temporary_path, LATEST_IMAGE_PATH)
        finally:
            temporary_path.unlink(missing_ok=True)

        print(f"Зображення отримано: {width}x{height}")
        print("Останнє зображення:", LATEST_IMAGE_PATH)
        print("Збережена копія:", history_path)
        capture = {
            "width": width,
            "height": height,
            "image_path": str(LATEST_IMAGE_PATH),
            "history_path": str(history_path),
            "text": None,
            "confidence": None,
            "ocr_error": None,
        }

        # The firmware need not wait for slow CPU inference or a model switch.
        try:
            response = clear_display(connection)
            released = True
            print("ESP32:", response or "відповідь на очищення не отримана")
        except Exception as error:
            print(f"Не вдалося очистити дисплей: {error}")

        if open_preview:
            if open_in_vscode(LATEST_IMAGE_PATH):
                print("Зображення відкрито у VS Code.")
            else:
                print("Не знайдено команду code. Відкрийте latest.png вручну.")

        # A broken torch/OCR installation must not discard a valid capture.
        try:
            from touch_ocr_trocr import recognize_touch
            result = recognize_touch(LATEST_IMAGE_PATH, show_viewer=show_viewer)
            capture["text"] = str(result)
            capture["confidence"] = getattr(result, "confidence", None)
        except Exception as error:
            capture["ocr_error"] = f"{type(error).__name__}: {error}"
            print(f"Розпізнавання недоступне: {type(error).__name__}: {error}")
            print("PNG збережено; перевірте залежності OCR окремо.")
        return capture
    finally:
        if not released:
            try:
                response = clear_display(connection)
                print("ESP32:", response or "відповідь на очищення не отримана")
            except Exception as error:
                print(f"Не вдалося очистити дисплей: {error}")
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Не відкривати PNG автоматично у VS Code",
    )
    arguments = parser.parse_args()
    try:
        import serial
    except ImportError as error:
        parser.error(f"Потрібен pyserial: {error}")
    try:
        from touch_ocr_trocr import warm_up
        warm_up()
    except Exception as error:
        print(f"Не вдалося завантажити TrOCR заздалегідь: {error}")
        print("Захоплення зображень усе одно буде доступне.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    print("Підключення до ESP32:", arguments.port)

    with serial.Serial(
        arguments.port,
        arguments.baud,
        timeout=1,
        write_timeout=15,
    ) as connection:
        time.sleep(2)

        try:
            while True:
                wait_for_capture_request(connection)

                try:
                    capture_once(
                        connection,
                        open_preview=not arguments.no_preview,
                    )
                except Exception as error:
                    print("Помилка отримання зображення:", error)
        except KeyboardInterrupt:
            print("\nРоботу завершено.")


if __name__ == "__main__":
    main()
