from pathlib import Path

from datasets import load_dataset


PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_DIR / "dataset" / "rukopys" / "images"
LABELS_DIR = PROJECT_DIR / "dataset" / "rukopys" / "labels"

TARGET_TOTAL = 100
MAX_PER_PAGE = 2

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)


def existing_dataset():
    texts = set()
    numbers = []

    for label_path in LABELS_DIR.glob("*.txt"):
        text = label_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        if text:
            texts.add(text)

        if label_path.stem.isdigit():
            numbers.append(int(label_path.stem))

    next_number = max(numbers, default=0) + 1

    return texts, next_number


existing_texts, next_number = existing_dataset()
saved_total = len(existing_texts)

print("Уже є унікальних рядків:", saved_total)
print("Потрібно отримати:", TARGET_TOTAL)
print("Підключення до RUKOPYS...")

dataset = load_dataset(
    "UkrainianCatholicUniversity/rukopys",
    "full",
    split="train",
    streaming=True,
)

for page_number, example in enumerate(
    dataset,
    start=1,
):
    if saved_total >= TARGET_TOTAL:
        break

    source = example.get("source") or "unknown"
    subject = example.get("subject") or "unknown"

    # Диктанти вже є в перших 20 прикладах.
    if source == "dictation":
        continue

    candidates = []

    for region in example.get("regions", []):
        if region.get("type") != "handwritten":
            continue

        if region.get("language") != "uk":
            continue

        if region.get("legibility") != "legible":
            continue

        text = (region.get("text") or "").strip()
        bbox = region.get("bbox")

        if len(text) < 3:
            continue

        if text in existing_texts:
            continue

        if not bbox or len(bbox) != 4:
            continue

        candidates.append((text, bbox))

        if len(candidates) >= MAX_PER_PAGE:
            break

    if not candidates:
        continue

    image = example["image"].convert("RGB")

    for text, bbox in candidates:
        x1, y1, x2, y2 = map(int, bbox)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.width, x2)
        y2 = min(image.height, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        crop = image.crop((x1, y1, x2, y2))

        file_name = f"{next_number:04d}"

        image_path = (
            IMAGES_DIR / f"{file_name}.png"
        )

        label_path = (
            LABELS_DIR / f"{file_name}.txt"
        )

        crop.save(image_path)

        label_path.write_text(
            text,
            encoding="utf-8",
        )

        existing_texts.add(text)
        saved_total += 1
        next_number += 1

        print(
            f"[{saved_total}/{TARGET_TOTAL}] "
            f"{file_name}.png | "
            f"{source} | {subject} | {text}"
        )

        if saved_total >= TARGET_TOTAL:
            break

print("\nГотово!")
print("Унікальних рядків:", saved_total)
print("Зображення:", IMAGES_DIR)
print("Тексти:", LABELS_DIR)