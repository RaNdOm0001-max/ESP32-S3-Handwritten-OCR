"""Direct TrOCR path for handwritten input from the ESP32 display."""

from pathlib import Path

from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results" / "touch_ocr"
PREPARED_IMAGE = RESULTS_DIR / "prepared.png"
RESULT_TEXT = RESULTS_DIR / "prepared.txt"


def warm_up():
    from trocr_touch import load_trocr

    load_trocr()


def recognize_touch(image_path, show_viewer=True):
    from trocr_touch import recognize_trocr

    image_path = Path(image_path)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Підготовка зображення для TrOCR...")
    with Image.open(image_path) as source:
        prepared = ImageOps.autocontrast(ImageOps.grayscale(source))
        prepared.save(PREPARED_IMAGE)

    print("Запуск TrOCR...")
    result = recognize_trocr(PREPARED_IMAGE)
    RESULT_TEXT.write_text(str(result), encoding="utf-8")
    print("\nРезультат TrOCR:")
    print(result or "[текст не знайдено]")
    confidence = getattr(result, "confidence", None)
    if confidence is not None:
        print(f"Впевненість моделі: {confidence:.1f}%")
    print("Результат:", RESULT_TEXT)

    if show_viewer:
        try:
            from ocr_viewer_bridge import update_viewer

            update_viewer(
                image_path,
                PREPARED_IMAGE,
                str(result),
                "TrOCR",
                confidence=confidence,
            )
        except (ImportError, OSError) as error:
            print(f"Вікно перегляду недоступне: {error}")

    return result
