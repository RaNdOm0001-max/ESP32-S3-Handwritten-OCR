import csv
import shutil
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT / "dataset" / "rukopys_lines"
TARGET = PROJECT / "dataset" / "rukopys_clean"

UKRAINIAN = (
    "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ"
    "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
)

ALLOWED = set(
    UKRAINIAN
    + "0123456789 "
    + ".,!?;:–—-()[]«»„“”\"'ʼ/№%+=°"
)

MIN_LENGTH = 8
MAX_LENGTH = 90


def rejection_reason(text):
    visible = "".join(text.split())

    if len(visible) < MIN_LENGTH:
        return "надто короткий"

    if len(text) > MAX_LENGTH:
        return "надто довгий"

    unknown = sorted(set(text) - ALLOWED)

    if unknown:
        return "сторонні символи: " + "".join(unknown)

    if not any(character in UKRAINIAN for character in text):
        return "немає українських літер"

    return None


def main():
    manifest_path = SOURCE / "manifest.csv"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Маніфест не знайдено: {manifest_path}"
        )

    if TARGET.exists():
        raise FileExistsError(
            f"Папка вже існує: {TARGET}\n"
            "Видаліть її лише перед повторним створенням."
        )

    images_target = TARGET / "images"
    labels_target = TARGET / "labels"

    images_target.mkdir(parents=True)
    labels_target.mkdir(parents=True)

    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        rows = list(reader)

    accepted = []
    rejected = Counter()
    rejected_examples = []

    for row in rows:
        image_source = SOURCE / row["image"]
        label_source = SOURCE / row["label"]

        if not image_source.exists() or not label_source.exists():
            rejected["немає пари файлів"] += 1
            continue

        text = label_source.read_text(
            encoding="utf-8-sig"
        ).strip()

        reason = rejection_reason(text)

        if reason is not None:
            rejected[reason] += 1

            if len(rejected_examples) < 20:
                rejected_examples.append(
                    (label_source.name, text, reason)
                )

            continue

        shutil.copy2(
            image_source,
            images_target / image_source.name,
        )

        shutil.copy2(
            label_source,
            labels_target / label_source.name,
        )

        row["text"] = text
        accepted.append(row)

    with (TARGET / "manifest.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(accepted)

    print("Очищення завершено.")
    print("Було прикладів:", len(rows))
    print("Залишилося:", len(accepted))
    print("Відхилено:", len(rows) - len(accepted))

    print("\nПричини відхилення:")

    for reason, count in rejected.most_common():
        print(f"  {count:4d} — {reason}")

    print("\nПриклади відхилених підписів:")

    for name, text, reason in rejected_examples:
        print(f"  {name}: {text!r}")
        print(f"    Причина: {reason}")

    print("\nНовий датасет:", TARGET)


if __name__ == "__main__":
    main()
