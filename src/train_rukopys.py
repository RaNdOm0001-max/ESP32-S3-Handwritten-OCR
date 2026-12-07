import argparse
import csv
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_model import CRNN


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "rukopys_lines"
MANIFEST_PATH = DATASET_DIR / "manifest.csv"

ORIGINAL_MODEL_PATH = (
    PROJECT_DIR / "models" / "ukrainian_crnn.pth"
)

BEST_MODEL_PATH = (
    PROJECT_DIR / "models" /
    "ukrainian_crnn_rukopys.pth"
)

LAST_MODEL_PATH = (
    PROJECT_DIR / "models" /
    "ukrainian_crnn_rukopys_last.pth"
)

BACKUP_PATH = (
    PROJECT_DIR / "models" / "backup" /
    "ukrainian_crnn_before_rukopys.pth"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Маніфест не знайдено: {MANIFEST_PATH}"
        )

    rows = []

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            image_path = DATASET_DIR / row["image"]
            label_path = DATASET_DIR / row["label"]

            if not image_path.exists():
                continue

            if not label_path.exists():
                continue

            text = label_path.read_text(
                encoding="utf-8"
            ).strip()

            if not text:
                continue

            row["text"] = text
            row["image_path"] = image_path
            row["label_path"] = label_path
            rows.append(row)

    if not rows:
        raise RuntimeError(
            "У маніфесті немає правильних прикладів."
        )

    return rows


def split_by_pages(rows, validation_part, seed):
    groups = {}

    for row in rows:
        key = (
            row.get("source", ""),
            row.get("page", ""),
        )

        groups.setdefault(key, []).append(row)

    group_keys = list(groups)
    random.Random(seed).shuffle(group_keys)

    validation_groups_count = max(
        1,
        round(len(group_keys) * validation_part),
    )

    validation_keys = set(
        group_keys[:validation_groups_count]
    )

    training_rows = []
    validation_rows = []

    for key, items in groups.items():
        if key in validation_keys:
            validation_rows.extend(items)
        else:
            training_rows.extend(items)

    if not training_rows or not validation_rows:
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)

        validation_size = max(
            1,
            round(len(shuffled) * validation_part),
        )

        validation_rows = shuffled[:validation_size]
        training_rows = shuffled[validation_size:]

    return training_rows, validation_rows


def prepare_image(
    image_path,
    image_height,
    image_width,
    training,
):
    with Image.open(image_path) as source:
        image = source.convert("L")

    if training:
        angle = random.uniform(-1.5, 1.5)

        image = image.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=255,
        )

        if random.random() < 0.25:
            image = image.filter(
                ImageFilter.MinFilter(3)
            )

        contrast = random.uniform(0.85, 1.25)

        image = ImageEnhance.Contrast(
            image
        ).enhance(contrast)

    image = ImageOps.autocontrast(image)

    original_width, original_height = image.size

    resized_width = round(
        original_width *
        image_height /
        max(original_height, 1)
    )

    resized_width = max(16, resized_width)
    resized_width = min(image_width, resized_width)

    image = image.resize(
        (resized_width, image_height),
        Image.Resampling.LANCZOS,
    )

    image_array = (
        np.asarray(image, dtype=np.float32) /
        255.0
    )

    image_array = 1.0 - image_array

    canvas = np.zeros(
        (image_height, image_width),
        dtype=np.float32,
    )

    canvas[:, :resized_width] = image_array

    tensor = torch.from_numpy(
        canvas
    ).unsqueeze(0)

    return tensor, resized_width


class HandwritingDataset(Dataset):
    def __init__(
        self,
        rows,
        characters,
        image_height,
        image_width,
        training,
    ):
        self.rows = rows
        self.characters = characters
        self.character_to_index = {
            character: index + 1
            for index, character
            in enumerate(characters)
        }

        self.image_height = image_height
        self.image_width = image_width
        self.training = training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        text = row["text"]

        image, resized_width = prepare_image(
            row["image_path"],
            self.image_height,
            self.image_width,
            self.training,
        )

        target = torch.tensor(
            [
                self.character_to_index[character]
                for character in text
            ],
            dtype=torch.long,
        )

        input_length = min(
            self.image_width // 4,
            max(
                len(target) + 4,
                resized_width // 4,
            ),
        )

        return (
            image,
            target,
            text,
            input_length,
        )


def make_collate(image_width):
    def collate(batch):
        images = torch.stack([
            item[0]
            for item in batch
        ])

        targets = torch.cat([
            item[1]
            for item in batch
        ])

        target_lengths = torch.tensor(
            [
                len(item[1])
                for item in batch
            ],
            dtype=torch.long,
        )

        input_lengths = torch.tensor(
            [
                item[3]
                for item in batch
            ],
            dtype=torch.long,
        )

        texts = [
            item[2]
            for item in batch
        ]

        return (
            images,
            targets,
            input_lengths,
            target_lengths,
            texts,
        )

    return collate


def decode_one(log_probabilities, characters):
    indexes = torch.argmax(
        log_probabilities,
        dim=1,
    )

    result = []
    previous = -1

    for index in indexes.tolist():
        if index != 0 and index != previous:
            result.append(
                characters[index - 1]
            )

        previous = index

    return "".join(result)


def edit_distance(left, right):
    previous = list(
        range(len(right) + 1)
    )

    for left_index, left_character in enumerate(
        left,
        start=1,
    ):
        current = [left_index]

        for right_index, right_character in enumerate(
            right,
            start=1,
        ):
            insertion = current[right_index - 1] + 1
            deletion = previous[right_index] + 1

            replacement = (
                previous[right_index - 1] +
                (
                    0
                    if left_character == right_character
                    else 1
                )
            )

            current.append(
                min(
                    insertion,
                    deletion,
                    replacement,
                )
            )

        previous = current

    return previous[-1]


def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
):
    model.train()
    total_loss = 0.0

    for batch_number, batch in enumerate(
        loader,
        start=1,
    ):
        (
            images,
            targets,
            input_lengths,
            target_lengths,
            _,
        ) = batch

        optimizer.zero_grad(
            set_to_none=True
        )

        log_probabilities = model(
            images
        ).log_softmax(dim=2)

        loss = criterion(
            log_probabilities,
            targets,
            input_lengths,
            target_lengths,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()
        total_loss += loss.item()

        if batch_number % 50 == 0:
            print(
                f"  пакет {batch_number:03d}/"
                f"{len(loader):03d} | "
                f"помилка {loss.item():.4f}"
            )

    return total_loss / max(len(loader), 1)


def validate(
    model,
    loader,
    criterion,
    characters,
):
    model.eval()

    total_loss = 0.0
    total_distance = 0
    total_characters = 0
    example = None

    with torch.no_grad():
        for batch in loader:
            (
                images,
                targets,
                input_lengths,
                target_lengths,
                texts,
            ) = batch

            log_probabilities = model(
                images
            ).log_softmax(dim=2)

            loss = criterion(
                log_probabilities,
                targets,
                input_lengths,
                target_lengths,
            )

            total_loss += loss.item()

            for batch_index, expected in enumerate(texts):
                prediction = decode_one(
                    log_probabilities[
                        :, batch_index, :
                    ],
                    characters,
                )

                total_distance += edit_distance(
                    expected,
                    prediction,
                )

                total_characters += max(
                    len(expected),
                    1,
                )

                if example is None:
                    example = (
                        expected,
                        prediction,
                    )

    average_loss = (
        total_loss /
        max(len(loader), 1)
    )

    character_error_rate = (
        total_distance /
        max(total_characters, 1)
    )

    return (
        average_loss,
        character_error_rate,
        example,
    )


def save_checkpoint(
    path,
    model,
    characters,
    image_height,
    image_width,
    epoch,
    training_loss,
    validation_loss,
    character_error_rate,
    training_samples,
    validation_samples,
):
    checkpoint = {
        "model_state": model.state_dict(),
        "characters": characters,
        "image_height": image_height,
        "image_width": image_width,
        "epoch": epoch,
        "loss": training_loss,
        "validation_loss": validation_loss,
        "character_error_rate": character_error_rate,
        "training_samples": training_samples,
        "validation_samples": validation_samples,
        "dataset": "RUKOPYS",
    }

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0001,
    )

    parser.add_argument(
        "--validation-part",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    arguments = parser.parse_args()

    torch.set_num_threads(
        arguments.threads
    )

    set_seed(arguments.seed)

    if not ORIGINAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не знайдено: "
            f"{ORIGINAL_MODEL_PATH}"
        )

    BACKUP_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not BACKUP_PATH.exists():
        shutil.copy2(
            ORIGINAL_MODEL_PATH,
            BACKUP_PATH,
        )

        print(
            "Резервна копія:",
            BACKUP_PATH,
        )

    source_model_path = (
        BEST_MODEL_PATH
        if BEST_MODEL_PATH.exists()
        else ORIGINAL_MODEL_PATH
    )

    print(
        "?????? ??? ???????????:",
        source_model_path,
    )

    checkpoint = torch.load(
        source_model_path,
        map_location="cpu",
        weights_only=False,
    )

    old_characters = list(
        checkpoint["characters"]
    )

    image_height = int(
        checkpoint["image_height"]
    )

    image_width = int(
        checkpoint["image_width"]
    )

    rows = read_manifest()

    dataset_characters = set()

    for row in rows:
        dataset_characters.update(
            row["text"]
        )

    new_characters = sorted(
        dataset_characters -
        set(old_characters)
    )

    characters = (
        old_characters +
        new_characters
    )

    print("Усього прикладів:", len(rows))
    print(
        "Старий алфавіт:",
        len(old_characters),
    )
    print(
        "Нові символи:",
        repr("".join(new_characters)),
    )
    print(
        "Новий алфавіт:",
        len(characters),
    )

    training_rows, validation_rows = split_by_pages(
        rows,
        arguments.validation_part,
        arguments.seed,
    )

    print(
        "Навчальних рядків:",
        len(training_rows),
    )

    print(
        "Перевірочних рядків:",
        len(validation_rows),
    )

    training_dataset = HandwritingDataset(
        training_rows,
        characters,
        image_height,
        image_width,
        training=True,
    )

    validation_dataset = HandwritingDataset(
        validation_rows,
        characters,
        image_height,
        image_width,
        training=False,
    )

    collate = make_collate(
        image_width
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=arguments.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=arguments.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    model = CRNN(
        number_of_classes=len(characters) + 1
    )

    old_state = checkpoint["model_state"]

    backbone_state = {
        key: value
        for key, value in old_state.items()
        if not key.startswith("classifier.")
    }

    model.load_state_dict(
        backbone_state,
        strict=False,
    )

    old_class_count = (
        old_state["classifier.weight"].shape[0]
    )

    with torch.no_grad():
        model.classifier.weight[
            :old_class_count
        ].copy_(
            old_state["classifier.weight"]
        )

        model.classifier.bias[
            :old_class_count
        ].copy_(
            old_state["classifier.bias"]
        )

    criterion = nn.CTCLoss(
        blank=0,
        zero_infinity=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=0.0001,
    )

    BEST_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    previous_samples = (
        int(checkpoint.get("training_samples", 0)) +
        int(checkpoint.get("validation_samples", 0))
    )

    if previous_samples == len(rows):
        best_error_rate = float(
            checkpoint.get(
                "character_error_rate",
                float("inf"),
            )
        )

        print(
            "??????????? ?? ???? ?????? ????????."
        )

        print(
            "?????????? ????????? CER:",
            best_error_rate,
        )
    else:
        best_error_rate = float("inf")

        print(
            "??????? ???????:",
            previous_samples,
            "->",
            len(rows),
        )

        print(
            "CER ??? ????? ???????????? "
            "??????? ??????????? ??????."
        )

    print()
    print("Початок навчання на CPU...")

    for epoch in range(
        1,
        arguments.epochs + 1,
    ):
        training_loss = train_epoch(
            model,
            training_loader,
            criterion,
            optimizer,
        )

        (
            validation_loss,
            error_rate,
            example,
        ) = validate(
            model,
            validation_loader,
            criterion,
            characters,
        )

        marker = ""

        if error_rate < best_error_rate:
            best_error_rate = error_rate
            marker = " | найкращу модель збережено"

            save_checkpoint(
                BEST_MODEL_PATH,
                model,
                characters,
                image_height,
                image_width,
                epoch,
                training_loss,
                validation_loss,
                error_rate,
                len(training_rows),
                len(validation_rows),
            )

        save_checkpoint(
            LAST_MODEL_PATH,
            model,
            characters,
            image_height,
            image_width,
            epoch,
            training_loss,
            validation_loss,
            error_rate,
            len(training_rows),
            len(validation_rows),
        )

        print()
        print(
            f"Епоха {epoch:02d}/"
            f"{arguments.epochs:02d} | "
            f"train {training_loss:.4f} | "
            f"validation {validation_loss:.4f} | "
            f"CER {error_rate:.3f}"
            f"{marker}"
        )

        if example is not None:
            expected, prediction = example

            print(
                "  Правильно:",
                expected[:100],
            )

            print(
                "  Модель:",
                prediction[:100] or "[порожньо]",
            )

    print()
    print("Навчання завершено.")
    print("Найкраща модель:", BEST_MODEL_PATH)
    print("Остання модель:", LAST_MODEL_PATH)
    print("Стара модель не змінена.")
    print("Резервна копія:", BACKUP_PATH)


if __name__ == "__main__":
    main()
