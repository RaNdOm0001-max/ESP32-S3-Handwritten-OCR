"""Fine-tune original TrOCR on reviewed ESP32 images; keep latest 3 untouched for a final test.

Run from D:\\Project_esp32_draw with src/train_trocr_touch_adapt.py. The original
checkpoint and live OCR script are never modified. 8 GB RAM: train decoder only.
"""

import argparse
import csv
import gc
import json
import random
from pathlib import Path

from PIL import Image, ImageOps


PROJECT = Path(__file__).resolve().parent.parent
TEST_NAMES = (
    "20261203_180031_drawing.png",  # РОБОТ
    "20261203_180159_drawing.png",  # БРАТ
    "20261203_180309_drawing.png",  # ГУРТ
)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        curr = [i]
        for j, char_b in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1,
                            prev[j - 1] + (char_a != char_b)))
        prev = curr
    return prev[-1]


def load_labels(path):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            raw, truth = row["image"].strip(), row["text"].strip()
            if not raw or not truth:
                continue
            # Earlier versions of the labeling tool duplicated the history prefix.
            # Resolve by the saved history filename, retaining the reviewed text.
            image = (PROJECT / "results" / "touch_capture" / "history"
                     / Path(raw.replace("\\", "/")).name).resolve()
            if not image.is_file():
                raise FileNotFoundError(image)
            if image in records and records[image] != truth:
                raise ValueError(f"Conflicting labels for {image}")
            records[image] = truth
    return records


def split_records(records):
    test = [(path, truth) for path, truth in records.items()
            if path.name in TEST_NAMES]
    if len(test) != 3:
        raise ValueError("Expected three reviewed test images: " + ", ".join(TEST_NAMES))
    remaining = [(path, truth) for path, truth in records.items()
                 if path.name not in TEST_NAMES]
    random.Random(4203).shuffle(remaining)
    # Validation is chosen by whole word to prevent duplicates appearing in training.
    val_texts = set()
    for _, truth in remaining:
        if len(val_texts) >= 4:
            break
        val_texts.add(truth.casefold())
    validation = [(p, t) for p, t in remaining if t.casefold() in val_texts]
    training = [(p, t) for p, t in remaining if t.casefold() not in val_texts]
    if len(training) < 15 or len(validation) < 4:
        raise ValueError(f"Need at least 15 train + 4 validation + 3 test images; "
                         f"got {len(training)} + {len(validation)} + {len(test)}")
    return training, validation, test


def pixels(path, processor):
    with Image.open(path) as source:
        image = ImageOps.autocontrast(ImageOps.grayscale(source)).convert("RGB")
    return processor(images=image, return_tensors="pt").pixel_values


def evaluate(model, processor, examples):
    import torch
    model.eval()
    edits = chars = 0
    details = []
    with torch.inference_mode():
        for path, truth in examples:
            sequence = model.generate(pixels(path, processor), max_length=32,
                                      num_beams=4, early_stopping=True)
            result = processor.batch_decode(sequence, skip_special_tokens=True)[0].strip()
            edits += edit_distance(result.casefold(), truth.casefold())
            chars += len(truth)
            details.append({"image": path.name, "truth": truth, "prediction": result})
    return round(edits / max(chars, 1), 4), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=PROJECT / "dataset" / "touch_labels_reviewed.csv")
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "models" / "trocr_touch_adapt_candidate")
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not args.csv.is_file():
        parser.error(f"Labels missing: {args.csv}")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output already exists: {output}; use another --output")
    training, validation, test = split_records(load_labels(args.csv))
    print(f"Train: {len(training)}; validation: {len(validation)}; untouched test: {len(test)}", flush=True)

    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from transformers.optimization import Adafactor
    from trocr_touch import find_model_directory

    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(4203)
    source = find_model_directory()
    print("Source:", source, flush=True)
    processor = TrOCRProcessor.from_pretrained(source, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(source, local_files_only=True)
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    print("Encoder frozen; decoder trains on CPU", flush=True)
    base_val, _ = evaluate(model, processor, validation)
    base_test, base_details = evaluate(model, processor, test)
    print(f"Original: validation CER={base_val:.4f}; test CER={base_test:.4f}", flush=True)

    tokenized = []
    if processor.tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS token")
    for path, truth in training:
        token_ids = processor.tokenizer(truth, add_special_tokens=False).input_ids
        if not token_ids or processor.tokenizer.unk_token_id in token_ids or len(token_ids) > 30:
            raise ValueError(f"Unsupported or too long label: {path.name}: {truth!r}")
        tokenized.append((path, token_ids + [processor.tokenizer.eos_token_id]))
    optimizer = Adafactor((p for p in model.parameters() if p.requires_grad),
                         lr=5e-6, scale_parameter=False, relative_step=False)
    rng = random.Random(4204)
    rng.shuffle(tokenized)
    cursor = 0
    best_val = base_val
    best_step = 0
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(2):
            if cursor == len(tokenized):
                rng.shuffle(tokenized)
                cursor = 0
            path, ids = tokenized[cursor]
            cursor += 1
            labels = torch.tensor([ids])
            loss = model(pixel_values=pixels(path, processor), labels=labels).loss
            (loss / 2).backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        if step % 10 != 0 and step != args.steps:
            continue
        val_cer, _ = evaluate(model, processor, validation)
        print(f"Step {step}/{args.steps}: validation CER={val_cer:.4f}", flush=True)
        if val_cer < best_val:
            best_val = val_cer
            best_step = step
            output.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output, safe_serialization=True)
            processor.save_pretrained(output)
            print("Saved better validation checkpoint:", output, flush=True)

    del loss, labels, optimizer, model
    gc.collect()
    if not best_step:
        print("No validation improvement. Original model remains the only recommended model.")
        return
    model = VisionEncoderDecoderModel.from_pretrained(output, local_files_only=True)
    test_cer, test_details = evaluate(model, processor, test)
    print(f"TEST: original CER={base_test:.4f}; candidate CER={test_cer:.4f}", flush=True)
    for original, candidate in zip(base_details, test_details):
        print(f"{original['image']}: {original['truth']!r} -> "
              f"original {original['prediction']!r}, candidate {candidate['prediction']!r}")
    (output / "touch_adapt_metrics.json").write_text(json.dumps({
        "train": len(training), "validation": len(validation), "test": len(test),
        "best_step": best_step, "validation_cer_before": base_val,
        "validation_cer_best": best_val, "test_cer_before": base_test,
        "test_cer_candidate": test_cer, "test_examples": test_details,
        "note": "Test images were untouched during training and checkpoint selection; "
                "candidate is not installed in live OCR."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Original live model unchanged. Compare the test outputs before any switch.")


if __name__ == "__main__":
    main()
