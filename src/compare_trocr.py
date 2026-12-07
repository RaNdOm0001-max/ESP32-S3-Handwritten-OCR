"""Compare original and fine-tuned TrOCR on one labeled ESP32 PNG.

Loads one model at a time to fit a machine with 8 GB of RAM.
"""

import argparse
import gc
from pathlib import Path


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--text", help="Correct transcription, e.g. БУЛКА")
    parser.add_argument("--trained", type=Path,
                        default=Path("models/trocr_rukopys_pilot"))
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if not args.trained.is_dir():
        parser.error(f"Trained model not found: {args.trained}")

    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from trocr_touch import find_model_directory, prepare_image

    torch.set_num_threads(min(4, torch.get_num_threads()))
    image = prepare_image(args.image)
    for name, directory in (("Original", find_model_directory()),
                            ("Pilot", args.trained)):
        print(f"Loading {name}...", flush=True)
        processor = TrOCRProcessor.from_pretrained(directory, local_files_only=True)
        model = VisionEncoderDecoderModel.from_pretrained(directory,
                                                          local_files_only=True)
        model.eval()
        with torch.inference_mode():
            pixel_values = processor(images=image, return_tensors="pt").pixel_values
            generated = model.generate(pixel_values, max_length=32, num_beams=4,
                                       early_stopping=True)
        result = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        print(f"{name}: {result!r}")
        if args.text:
            print(f"  CER: {distance(result, args.text) / max(1, len(args.text)):.3f}")
        del model, processor, pixel_values, generated
        gc.collect()


if __name__ == "__main__":
    main()
