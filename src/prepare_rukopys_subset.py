import argparse
import csv
import io
from pathlib import Path

from datasets import load_dataset
from PIL import Image


DATASET_NAME = "UkrainianCatholicUniversity/rukopys"


def as_image(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")

    if isinstance(value, dict):
        if value.get("bytes"):
            return Image.open(
                io.BytesIO(value["bytes"])
            ).convert("RGB")

        if value.get("path"):
            return Image.open(
                value["path"]
            ).convert("RGB")

    return Image.open(value).convert("RGB")


def is_valid_region(region):
    text = str(region.get("text") or "").strip()

    return (
        region.get("type") == "handwritten"
        and region.get("language") == "uk"
        and region.get("legibility") == "legible"
        and 2 <= len(text) <= 100
        and len(region.get("bbox") or []) == 4
    )


def crop_region(image, bbox, margin=8):
    x1, y1, x2, y2 = [
        int(round(value))
        for value in bbox
    ]

    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(image.width, x2 + margin)
    y2 = min(image.height, y2 + margin)

    if x2 - x1 < 8 or y2 - y1 < 8:
        return None

    return image.crop((x1, y1, x2, y2))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        default="dataset/rukopys_lines",
    )

    parser.add_argument(
        "--max-lines",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--max-pages",
        type=int,
        default=50,
    )

    arguments = parser.parse_args()

    output_directory = Path(
        arguments.output
    ).resolve()

    images_directory = (
        output_directory / "images"
    )

    labels_directory = (
        output_directory / "labels"
    )

    manifest_path = (
        output_directory / "manifest.csv"
    )

    images_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Підключення до RUKOPYS...")

    dataset = load_dataset(
        DATASET_NAME,
        "full",
        split="train",
        streaming=True,
    )

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=1000,
    )

    allowed_sources = {
        "dictation",
        "school",
    }

    manifest_rows = []
    page_count = 0
    line_count = 0

    for record in dataset:
        source = str(
            record.get("source") or ""
        )

        if source not in allowed_sources:
            continue

        page_count += 1

        if page_count > arguments.max_pages:
            break

        try:
            page_image = as_image(
                record["image"]
            )
        except Exception as error:
            print(
                f"Сторінку пропущено: {error}"
            )
            continue

        regions = record.get("regions") or []

        for region_number, region in enumerate(
            regions
        ):
            if not is_valid_region(region):
                continue

            cropped_image = crop_region(
                page_image,
                region["bbox"],
            )

            if cropped_image is None:
                continue

            line_count += 1

            name = f"rukopys_{line_count:05d}"

            image_path = (
                images_directory /
                f"{name}.png"
            )

            label_path = (
                labels_directory /
                f"{name}.txt"
            )

            text = str(
                region["text"]
            ).strip()

            cropped_image.save(
                image_path,
                format="PNG",
                optimize=True,
            )

            label_path.write_text(
                text,
                encoding="utf-8",
            )

            manifest_rows.append({
                "image": image_path.relative_to(
                    output_directory
                ).as_posix(),
                "label": label_path.relative_to(
                    output_directory
                ).as_posix(),
                "text": text,
                "source": source,
                "page": page_count,
                "region": region_number,
            })

            if line_count % 10 == 0:
                print(
                    f"Підготовлено рядків: "
                    f"{line_count}"
                )

            if line_count >= arguments.max_lines:
                break

        if line_count >= arguments.max_lines:
            break

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "label",
                "text",
                "source",
                "page",
                "region",
            ],
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    print()
    print("Підготовку завершено.")
    print("Оброблено сторінок:", page_count)
    print("Підготовлено рядків:", line_count)
    print("Папка:", output_directory)
    print("Маніфест:", manifest_path)

    if line_count == 0:
        raise RuntimeError(
            "Не знайдено придатних рядків."
        )


if __name__ == "__main__":
    main()
