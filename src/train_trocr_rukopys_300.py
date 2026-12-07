"""Fine-tune the existing local TrOCR on verified RUKOPYS line crops.

The official RUKOPYS test split is never downloaded or used here. This pilot
samples pages from the human-annotated train split only, then holds out whole
pages for validation. It does not overwrite the original model snapshot.
"""

import argparse
import json
import random
import unicodedata
from pathlib import Path


REPO = "UkrainianCatholicUniversity/rukopys"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=100,
                        help="Training pages to consider (default: 100)")
    parser.add_argument("--max-lines", type=int, default=300,
                        help="Maximum training line crops (default: 300)")
    parser.add_argument("--steps", type=int, default=150,
                        help="Optimizer steps; 150 x 2 samples cover 300 lines")
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--validation-lines", type=int, default=30)
    parser.add_argument("--train-encoder", action="store_true",
                        help="Train visual encoder too (needs more RAM)")
    parser.add_argument("--output", type=Path,
                        default=Path("models/trocr_rukopys_300"))
    return parser.parse_args()


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def get_lines(pages, rng, maximum):
    lines = []
    for page in pages:
        regions = [region for region in page.get("regions", [])
                   if region.get("type") == "handwritten"
                   and region.get("language") == "uk"
                   and region.get("legibility") == "legible"
                   and 2 <= len(region.get("text", "")) <= 75
                   and "[illegible]" not in region.get("text", "")
                   and "~~" not in region.get("text", "")]
        rng.shuffle(regions)
        lines.extend((page, region) for region in regions[:8])
        if len(lines) >= maximum:
            break
    return lines[:maximum]


def prepare_records(args, processor):
    from huggingface_hub import hf_hub_download
    from PIL import Image, ImageOps

    rng = random.Random(42)
    project = Path(__file__).resolve().parent.parent
    cache = project / "dataset" / "rukopys_trocr_cache"
    cache.mkdir(parents=True, exist_ok=True)
    crops = cache / "line_crops"
    crops.mkdir(exist_ok=True)
    metadata = hf_hub_download(repo_id=REPO, repo_type="dataset",
                               filename="train/metadata.jsonl", local_dir=cache)
    pages = [json.loads(line) for line in Path(metadata).open(encoding="utf-8")]
    pages = [p for p in pages if p.get("source") in ("school", "university", "dictation")]
    rng.shuffle(pages)
    val_count = max(8, round(args.pages * .2))
    train_pages = pages[:args.pages]
    val_pages = pages[args.pages:args.pages + val_count]
    if len(train_pages) < args.pages or len(val_pages) < val_count:
        raise ValueError("Not enough eligible pages in RUKOPYS train split")
    selected = [("train", *item) for item in get_lines(train_pages, rng, args.max_lines)]
    selected += [("validation", *item) for item in get_lines(val_pages, rng, args.validation_lines)]
    if not selected or not any(kind == "validation" for kind, _, _ in selected):
        raise ValueError("No usable labeled lines")

    records = {"train": [], "validation": []}
    for index, (kind, page, region) in enumerate(selected):
        label = unicodedata.normalize("NFC", region["text"].strip())
        tokens = processor.tokenizer(label, add_special_tokens=False).input_ids
        eos = processor.tokenizer.eos_token_id
        if eos is None:
            raise ValueError("TrOCR tokenizer has no end-of-sequence token")
        if not tokens or processor.tokenizer.unk_token_id in tokens or len(tokens) > 60:
            continue
        tokens = tokens + [eos]
        name = "train/" + page["file_name"]
        try:
            original = hf_hub_download(repo_id=REPO, repo_type="dataset",
                                       filename=name, local_dir=cache)
            with Image.open(original) as source:
                source = ImageOps.exif_transpose(source)
                x1, y1, x2, y2 = (int(v) for v in region["bbox"])
                pad_x = max(3, round((x2 - x1) * .02))
                pad_y = max(3, round((y2 - y1) * .10))
                box = (max(0, x1-pad_x), max(0, y1-pad_y),
                       min(source.width, x2+pad_x), min(source.height, y2+pad_y))
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                image = source.crop(box).convert("L")
                image = ImageOps.autocontrast(image).convert("RGB")
                crop_path = crops / f"{kind}_{index:05d}.png"
                image.save(crop_path)
            records[kind].append((crop_path, tokens, label))
        except Exception as exc:
            print(f"Skipped {name}: {exc}")
    if len(records["train"]) < 10 or len(records["validation"]) < 3:
        raise RuntimeError("Too few usable line crops; check network and annotation filters")
    print("Lines: train", len(records["train"]), "validation", len(records["validation"]))
    return records


def pixels_for(path, processor, device):
    from PIL import Image
    with Image.open(path) as image:
        return processor(images=image.convert("RGB"),
                         return_tensors="pt").pixel_values.to(device)


def evaluate(model, processor, records, device):
    import torch
    model.eval()
    errors = chars = 0
    with torch.inference_mode():
        for path, _, truth in records:
            output = model.generate(pixels_for(path, processor, device), max_length=80,
                                    num_beams=1)
            predicted = processor.batch_decode(output, skip_special_tokens=True)[0].strip()
            errors += distance(predicted, truth)
            chars += len(truth)
    return round(errors / max(chars, 1), 4)


def main():
    args = arguments()
    if min(args.pages, args.max_lines, args.steps, args.accumulation, args.validation_lines) < 1:
        raise ValueError("All counts must be positive")
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from transformers.optimization import Adafactor
    from trocr_touch import find_model_directory

    project = Path(__file__).resolve().parent.parent
    model_dir = find_model_directory()
    output = args.output if args.output.is_absolute() else project / args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output exists: {output}; choose another --output")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Model:", model_dir, "device:", device)
    processor = TrOCRProcessor.from_pretrained(model_dir, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir, local_files_only=True).to(device)
    if not args.train_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
        print("Encoder frozen for lower memory usage")
    records = prepare_records(args, processor)
    baseline = evaluate(model, processor, records["validation"], device)
    print("CER before:", baseline)
    optimizer = Adafactor((p for p in model.parameters() if p.requires_grad),
                         lr=2e-5, scale_parameter=False, relative_step=False)
    rng = random.Random(20261129)
    train_order = list(records["train"])
    rng.shuffle(train_order)
    cursor = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        total = 0
        for _ in range(args.accumulation):
            if cursor == len(train_order):
                rng.shuffle(train_order)
                cursor = 0
            path, tokens, _ = train_order[cursor]
            cursor += 1
            labels = torch.tensor([tokens], device=device)
            loss = model(pixel_values=pixels_for(path, processor, device), labels=labels).loss
            (loss / args.accumulation).backward()
            total += loss.item() / args.accumulation
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == 1 or step % 10 == 0:
            print(f"Step {step}/{args.steps} loss={total:.3f}", flush=True)
    after = evaluate(model, processor, records["validation"], device)
    print("CER after:", after)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    processor.save_pretrained(output)
    (output / "training_metrics.json").write_text(json.dumps({
        "dataset": REPO, "model_source": str(model_dir), "train_lines": len(records["train"]),
        "validation_lines": len(records["validation"]), "steps": args.steps,
        "training_examples_seen": args.steps * args.accumulation,
        "encoder_trained": args.train_encoder, "cer_before": baseline, "cer_after": after,
        "note": "Validation is a page-disjoint pilot subset of the official train split; test split unused."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved model:", output)
    print("Original model unchanged. Do not switch inference until separately tested.")


if __name__ == "__main__":
    main()
