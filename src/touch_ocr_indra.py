import subprocess
import sys
from pathlib import Path

from ocr_viewer_bridge import update_viewer
from trocr_touch import recognize_trocr


PROJECT_DIR = Path(__file__).resolve().parent.parent
OCR_DIR = PROJECT_DIR / "results" / "touch_ocr"
PREPARED_IMAGE = OCR_DIR / "prepared.png"
PREPARED_TEXT = OCR_DIR / "prepared.txt"

PREPARE_SCRIPT = (
    PROJECT_DIR / "src" / "prepare_touch_for_ocr.py"
)

INDRA_EXE = (
    PROJECT_DIR / ".venv" / "Scripts" / "indra-ocr.exe"
)


def recognize_touch(image_path):
    image_path = Path(image_path)
    OCR_DIR.mkdir(parents=True, exist_ok=True)

    text = ""
    engine = ""
    confidence = None

    print()
    print("ідготовка зображення для OCR...")

    try:
        if PREPARED_TEXT.exists():
            PREPARED_TEXT.unlink()

        preparation = subprocess.run(
            [
                sys.executable,
                str(PREPARE_SCRIPT),
                "--image",
                str(image_path),
                "--output",
                str(PREPARED_IMAGE),
            ],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            errors="replace",
        )

        if preparation.returncode != 0:
            print("е вдалося підготувати зображення.")
            print(
                preparation.stderr.strip()
                or preparation.stdout.strip()
            )
            return ""

        print("апуск Indra OCR...")

        recognition = subprocess.run(
            [
                str(INDRA_EXE),
                str(PREPARED_IMAGE),
                "--format",
                "text",
                "--out",
                str(OCR_DIR),
                "--timings",
            ],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            errors="replace",
        )

        if (
            recognition.returncode == 0
            and PREPARED_TEXT.exists()
        ):
            text = PREPARED_TEXT.read_text(
                encoding="utf-8-sig",
            ).strip()

        if text:
            engine = "Indra"
            confidence = None

            print()
            print("езультат Indra:")
            print(text)

        else:
            print()
            print(
                "Indra не знайшла текст — "
                "запускаємо українську TrOCR..."
            )

            trocr_result = recognize_trocr(
                PREPARED_IMAGE
            )

            # ажливо: спочатку забираємо confidence,
            # а вже потім перетворюємо результат на текст.
            confidence = getattr(
                trocr_result,
                "confidence",
                None,
            )

            text = str(trocr_result).strip()
            engine = "TrOCR"

            print()
            print("езультат TrOCR:")
            print(text or "[Текст не знайдено]")

            if confidence is not None:
                print(
                    f"певненість: "
                    f"{confidence:.1f}%"
                )

        PREPARED_TEXT.write_text(
            text,
            encoding="utf-8",
        )

        update_viewer(
            original_image=image_path,
            prepared_image=PREPARED_IMAGE,
            text=text,
            engine=engine,
            confidence=confidence,
        )

        print("икористана модель:", engine)
        print("езультат:", PREPARED_TEXT)
        print()

        return text

    except Exception as error:
        print("омилка автоматичного OCR:", error)
        print()
        return ""
