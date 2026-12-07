#!/usr/bin/env python3
"""Download only official RUKOPYS train lines containing rare Ukrainian letters.

The default run is a dry run: only ``train/metadata.jsonl`` is downloaded and
analysed.  Add ``--download`` after reviewing the report to fetch selected page
images, crop line boxes, and create a local image/label/manifest dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_ID = "UkrainianCatholicUniversity/rukopys"
DEFAULT_ACTIVE_DATASET = PROJECT_DIR / "dataset" / "rukopys_lines"
DEFAULT_OUTPUT_DATASET = PROJECT_DIR / "dataset" / "rukopys_rare_official"
DEFAULT_CACHE_DIR = PROJECT_DIR / ".hf_cache" / "rukopys_official"

# Characters below 50 occurrences in the current active dataset, plus ґ.
DEFAULT_TARGETS = "ҐЕЄЖИІЇЙНФХЦЧШЩЬЮЯґ"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Select and crop rare-letter lines from official RUKOPYS."
    )
    parser.add_argument("--active-dataset", type=Path, default=DEFAULT_ACTIVE_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DATASET)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--targets", default=DEFAULT_TARGETS)
    parser.add_argument("--target-total", type=int, default=50)
    parser.add_argument(
        "--annotation-sources",
        default="annotator",
        help="Comma-separated: annotator or annotator,volunteer.",
    )
    parser.add_argument("--max-lines-per-page", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Actually download selected pages and save crops. Without this: dry run.",
    )
    return parser.parse_args()


def resolved(path):
    return path if path.is_absolute() else PROJECT_DIR / path


def count_label_characters(labels_dir):
    counts = Counter()
    if not labels_dir.exists():
        return counts
    for path in labels_dir.rglob("*.txt"):
        text = path.read_text(encoding="utf-8-sig").strip()
        counts.update(unicodedata.normalize("NFC", text))
    return counts


def read_existing_keys(manifest_path):
    keys = set()
    if not manifest_path.exists():
        return keys
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            keys.add((row.get("page", ""), row.get("region", "")))
    return keys


def load_metadata(metadata_path):
    records = []
    with metadata_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"Invalid JSON in metadata line {line_number}: {error}"
                ) from error
    return records


def valid_region(region):
    if str(region.get("type", "")).lower() != "handwritten":
        return False
    if str(region.get("language", "")).lower() != "uk":
        return False
    if str(region.get("legibility", "")).lower() != "legible":
        return False
    text = str(region.get("text", "")).strip()
    if not text:
        return False
    if "~~" in text or "[illegible]" in text:
        return False
    bbox = region.get("bbox")
    return isinstance(bbox, list) and len(bbox) == 4


def collect_candidates(records, targets, allowed_sources, existing_keys):
    candidates = []
    metadata_counts = Counter()
    pages_with_target = defaultdict(set)

    for record in records:
        annotation_source = str(record.get("annotation_source", "")).lower()
        if annotation_source not in allowed_sources:
            continue

        file_name = str(record.get("file_name", ""))
        if not file_name:
            continue
        page_id = PurePosixPath(file_name).stem

        for region_index, region in enumerate(record.get("regions", [])):
            if not valid_region(region):
                continue
            text = unicodedata.normalize("NFC", str(region["text"]).strip())
            hits = Counter(character for character in text if character in targets)
            if not hits:
                continue

            for character, amount in hits.items():
                metadata_counts[character] += amount
                pages_with_target[character].add(page_id)

            key = (page_id, str(region_index))
            if key in existing_keys:
                continue

            candidates.append(
                {
                    "record": record,
                    "region": region,
                    "region_index": region_index,
                    "page_id": page_id,
                    "file_name": file_name,
                    "text": text,
                    "hits": hits,
                    "annotation_source": annotation_source,
                }
            )

    return candidates, metadata_counts, pages_with_target


def select_candidates(
    candidates,
    targets,
    current_counts,
    target_total,
    max_lines_per_page,
    seed,
):
    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    # Professional annotations first if volunteer data was explicitly enabled.
    shuffled.sort(key=lambda item: item["annotation_source"] != "annotator")

    selected = []
    selected_keys = set()
    projected = Counter(current_counts)
    page_counts = Counter()

    def needed(item):
        return any(
            projected[character] < target_total
            for character in item["hits"]
        )

    # First pass maximises page/writer diversity.
    for item in shuffled:
        if not needed(item):
            continue
        if page_counts[item["page_id"]] >= max_lines_per_page:
            continue
        key = (item["page_id"], item["region_index"])
        selected.append(item)
        selected_keys.add(key)
        page_counts[item["page_id"]] += 1
        projected.update(item["text"])

    # Second pass fills remaining deficits if a character is concentrated on
    # only a few pages and the diversity cap prevented reaching the target.
    for item in shuffled:
        key = (item["page_id"], item["region_index"])
        if key in selected_keys or not needed(item):
            continue
        selected.append(item)
        selected_keys.add(key)
        projected.update(item["text"])

    return selected, projected


def append_manifest(manifest_path, row):
    fields = ["image", "label", "text", "source", "page", "region"]
    write_header = not manifest_path.exists() or manifest_path.stat().st_size == 0
    with manifest_path.open("a", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def crop_region(page_image, bbox):
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    width, height = page_image.size
    region_width = max(1, x2 - x1)
    region_height = max(1, y2 - y1)
    padding = max(3, round(max(region_width, region_height) * 0.015))
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(width, x2 + padding)
    y2 = min(height, y2 + padding)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bbox after clamping: {bbox}")
    return page_image.crop((x1, y1, x2, y2))


def save_attribution(output_dir, revision):
    text = (
        "Source: RUKOPYS: Ukrainian Handwritten Text Recognition Dataset\n"
        "Authors: Dmytro Voitekh, Volodymyr Zmiivskyi, Oleksii Molchanovskyi, "
        "Roman Kyslyi, Mariana Romanyshyn\n"
        "Organization: Ukrainian Catholic University\n"
        "Repository: https://huggingface.co/datasets/"
        "UkrainianCatholicUniversity/rukopys\n"
        "License: CC BY 4.0\n"
        f"Revision requested: {revision}\n"
        "This local subset contains cropped human-annotated train regions.\n"
    )
    (output_dir / "SOURCE.txt").write_text(text, encoding="utf-8")


def download_and_crop(selected, output_dir, cache_dir, revision):
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    manifest_path = output_dir / "manifest.csv"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    save_attribution(output_dir, revision)

    page_paths = {}
    saved = 0
    for number, item in enumerate(selected, start=1):
        file_name = item["file_name"].replace("\\", "/")
        repo_file = f"train/{file_name}"
        if repo_file not in page_paths:
            print(f"Downloading page {len(page_paths) + 1}: {repo_file}")
            page_paths[repo_file] = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=repo_file,
                revision=revision,
                cache_dir=cache_dir,
            )

        region_index = item["region_index"]
        stem = f"official_{item['page_id']}_{region_index:03d}"
        image_path = images_dir / f"{stem}.png"
        label_path = labels_dir / f"{stem}.txt"
        if image_path.exists() and label_path.exists():
            continue

        with Image.open(page_paths[repo_file]) as source:
            page_image = ImageOps.exif_transpose(source).convert("RGB")
            crop = crop_region(page_image, item["region"]["bbox"])
            crop.save(image_path)

        label_path.write_text(item["text"], encoding="utf-8")
        record = item["record"]
        source_detail = str(record.get("source_detail", record.get("source", "unknown")))
        manifest_source = (
            f"official_{source_detail}_{item['annotation_source']}"
        )
        append_manifest(
            manifest_path,
            {
                "image": f"images/{image_path.name}",
                "label": f"labels/{label_path.name}",
                "text": item["text"],
                "source": manifest_source,
                "page": item["page_id"],
                "region": region_index,
            },
        )
        saved += 1
        if number % 10 == 0 or number == len(selected):
            print(f"Processed {number}/{len(selected)}; saved {saved}")

    return saved


def print_character_report(title, targets, counts, target_total=None):
    print(title)
    print("Символ | Кількість" + (" | До цілі" if target_total is not None else ""))
    for character in targets:
        if target_total is None:
            print(repr(character), counts[character])
        else:
            deficit = max(0, target_total - counts[character])
            print(repr(character), counts[character], deficit)


def main():
    arguments = parse_arguments()
    active_dataset = resolved(arguments.active_dataset)
    output_dir = resolved(arguments.output)
    cache_dir = resolved(arguments.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)

    targets = "".join(dict.fromkeys(unicodedata.normalize("NFC", arguments.targets)))
    allowed_sources = {
        item.strip().lower()
        for item in arguments.annotation_sources.split(",")
        if item.strip()
    }
    invalid_sources = allowed_sources - {"annotator", "volunteer"}
    if invalid_sources:
        raise ValueError(f"Unsupported annotation sources: {sorted(invalid_sources)}")

    print("Downloading train metadata only...")
    metadata_file = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename="train/metadata.jsonl",
        revision=arguments.revision,
        cache_dir=cache_dir,
    )
    records = load_metadata(Path(metadata_file))
    print("Metadata records:", len(records))

    active_counts = count_label_characters(active_dataset / "labels")
    output_counts = count_label_characters(output_dir / "labels")
    current_counts = active_counts + output_counts
    existing_keys = read_existing_keys(output_dir / "manifest.csv")

    candidates, available_counts, pages_with_target = collect_candidates(
        records, targets, allowed_sources, existing_keys
    )
    selected, projected = select_candidates(
        candidates,
        targets,
        current_counts,
        arguments.target_total,
        arguments.max_lines_per_page,
        arguments.seed,
    )

    print()
    print_character_report(
        "ПОТОЧНИЙ АКТИВНИЙ + РАНІШЕ ЗАВАНТАЖЕНИЙ ДАТАСЕТ:",
        targets,
        current_counts,
        arguments.target_total,
    )
    print()
    print("ДОСТУПНО В ОФІЦІЙНОМУ TRAIN З ОБРАНОЮ РОЗМІТКОЮ:")
    print("Символ | Входжень | Сторінок")
    for character in targets:
        print(
            repr(character),
            available_counts[character],
            len(pages_with_target[character]),
        )

    print()
    print("Відібрано рядків:", len(selected))
    print("Відібрано сторінок:", len({item['page_id'] for item in selected}))
    print_character_report(
        "ПРОГНОЗ ПІСЛЯ ДОДАВАННЯ:", targets, projected, arguments.target_total
    )

    remaining = {
        character: max(0, arguments.target_total - projected[character])
        for character in targets
        if projected[character] < arguments.target_total
    }
    if remaining:
        print()
        print("Не вистачатиме навіть після вибірки:", remaining)

    if not arguments.download:
        print()
        print("DRY RUN: зображення не завантажувалися.")
        print("Після перевірки запустіть ту саму команду з --download.")
        return

    print()
    print("Починається завантаження вибраних сторінок і вирізання рядків...")
    saved = download_and_crop(selected, output_dir, cache_dir, arguments.revision)
    print()
    print("Збережено нових рядків:", saved)
    print("Датасет:", output_dir)
    print("Manifest:", output_dir / "manifest.csv")
    print("Кеш на диску D:", cache_dir)


if __name__ == "__main__":
    main()
