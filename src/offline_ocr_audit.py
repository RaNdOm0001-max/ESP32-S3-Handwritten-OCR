"""Compare two local TrOCR models on saved ESP32 captures; no board needed.

Defaults to the two labeled captures already checked in the conversation.
An optional CSV with columns image,text adds other known examples.
"""

import argparse
import csv
import gc
import json
import time
from pathlib import Path

from PIL import Image, ImageOps


PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = [
    ("results/touch_capture/history/20261129_140817_drawing.png", "БУЛКА"),
    ("results/touch_capture/history/20261129_131516_drawing.png", "СУМА"),
]


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ch in enumerate(a, 1):
        curr = [i]
        for j, target in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1,
                            prev[j - 1] + (ch != target)))
        prev = curr
    return prev[-1]


def prepared_images(path):
    with Image.open(path) as source:
        gray = ImageOps.autocontrast(source.convert("L"))
    original = gray.convert("RGB")
    ink = gray.point(lambda value: 255 if value < 230 else 0)
    bbox = ink.getbbox()
    if bbox is None:
        return {"original": original}
    x1, y1, x2, y2 = bbox
    pad_x = max(12, round((x2 - x1) * 0.08))
    pad_y = max(10, round((y2 - y1) * 0.15))
    bounds = (max(0, x1 - pad_x), max(0, y1 - pad_y),
              min(gray.width, x2 + pad_x), min(gray.height, y2 + pad_y))
    if bounds == (0, 0, gray.width, gray.height):
        return {"original": original}
    return {"original": original, "crop": gray.crop(bounds).convert("RGB")}


def samples_from_args(args):
    if args.csv:
        with args.csv.open(encoding="utf-8-sig", newline="") as file:
            data = [(row["image"], row["text"]) for row in csv.DictReader(file)]
    else:
        data = DEFAULT_SAMPLES
    result = []
    for name, label in data:
        path = Path(name)
        if not path.is_absolute():
            path = PROJECT / path
        if not path.is_file():
            raise FileNotFoundError(f"Зображення не знайдено: {path}")
        if not label.strip():
            raise ValueError(f"Немає правильного підпису для {path}")
        result.append((path, label.strip()))
    if not result:
        raise ValueError("Не знайдено прикладів для перевірки")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        help="CSV з колонками image,text для додаткових прикладів")
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "results" / "metrics" / "offline_trocr_audit.json")
    args = parser.parse_args()
    examples = samples_from_args(args)

    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from trocr_touch import find_model_directory

    torch.set_num_threads(min(4, torch.get_num_threads()))
    models = (("original", find_model_directory()),
              ("rukopys", PROJECT / "models" / "trocr_rukopys_ready"))
    output = []
    for model_name, directory in models:
        if not (directory / "config.json").is_file():
            raise FileNotFoundError(f"Модель не знайдена: {directory}")
        print("Завантажую", model_name, flush=True)
        processor = TrOCRProcessor.from_pretrained(directory, local_files_only=True)
        model = VisionEncoderDecoderModel.from_pretrained(directory,
                                                          local_files_only=True).eval()
        with torch.inference_mode():
            for image_path, truth in examples:
                for variant, image in prepared_images(image_path).items():
                    started = time.monotonic()
                    pixels = processor(images=image, return_tensors="pt").pixel_values
                    generated = model.generate(pixels, max_length=32,
                                               num_beams=4, early_stopping=True)
                    predicted = processor.batch_decode(generated,
                                                        skip_special_tokens=True)[0].strip()
                    record = {
                        "model": model_name, "variant": variant,
                        "image": str(image_path), "truth": truth,
                        "predicted": predicted,
                        "cer_case_sensitive": round(edit_distance(predicted, truth) / len(truth), 3),
                        "cer_ignore_case": round(edit_distance(predicted.casefold(), truth.casefold()) /
                                                 len(truth.casefold()), 3),
                        "seconds": round(time.monotonic() - started, 2),
                    }
                    output.append(record)
                    print(f"{model_name:8s} {variant:8s} {truth!r} -> {predicted!r} "
                          f"CER(без регістру)={record['cer_ignore_case']:.3f}", flush=True)
        del model, processor
        gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print("Звіт:", args.output)
    print("Два слова не доводять загальну якість; перевіряйте нові написи окремо.")


if __name__ == "__main__":
    main()
