import warnings
from pathlib import Path

import easyocr
import numpy as np
from PIL import Image, ImageOps


warnings.filterwarnings(
    "ignore",
    message=".*torch.quantize_per_tensor.*",
)
warnings.filterwarnings(
    "ignore",
    message=".*pin_memory.*",
)

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module="easyocr.utils",
)

_reader = None

UKRAINIAN_UPPER = (
    "СТХШЩЬЯ"
)
UKRAINIAN_LOWER = UKRAINIAN_UPPER.lower()
ENGLISH = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"

ALLOWLIST = (
    UKRAINIAN_UPPER
    + UKRAINIAN_LOWER
    + ENGLISH
    + DIGITS
    + " '-+=.,!?"
)

CHAR_ALLOWLIST = UKRAINIAN_UPPER


def add_candidates(results, method, candidates):
    for item in results:
        if len(item) < 3:
            continue

        text = str(item[1]).strip()
        confidence = float(item[2])

        if not text:
            continue

        candidates.append(
            (confidence, text, method)
        )

        print(
            f"  {method}: {text!r}, "
            f"впевненість: {confidence:.3f}"
        )


def find_character_ranges(mask):
    active = mask.any(axis=0)
    ranges = []
    start = None

    for column, has_ink in enumerate(active):
        if has_ink and start is None:
            start = column
        elif not has_ink and start is not None:
            ranges.append([start, column])
            start = None

    if start is not None:
        ranges.append([start, len(active)])

    if not ranges:
        return []

    maximum_internal_gap = max(
        16,
        mask.shape[1] // 40,
    )

    merged = [ranges[0]]

    for left, right in ranges[1:]:
        gap = left - merged[-1][1]

        if gap <= maximum_internal_gap:
            merged[-1][1] = right
        else:
            merged.append([left, right])

    return [
        (left, right)
        for left, right in merged
        if right - left >= 5
    ]


def recognize_characters(prepared_path):
    prepared_path = Path(prepared_path)

    with Image.open(prepared_path) as image:
        grayscale = image.convert("L")
        array = np.asarray(grayscale)

    mask = array < 180
    ranges = find_character_ranges(mask)

    if not 2 <= len(ranges) <= 20:
        return "", 0.0

    character_dir = (
        prepared_path.parent / "characters"
    )
    character_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    characters = []
    confidences = []

    for index, (left, right) in enumerate(
        ranges,
        start=1,
    ):
        local_mask = mask[:, left:right]
        rows, columns = np.where(local_mask)

        if len(rows) < 10:
            continue

        top = max(0, int(rows.min()) - 15)
        bottom = min(
            array.shape[0],
            int(rows.max()) + 16,
        )

        crop = grayscale.crop(
            (left, top, right, bottom)
        )

        crop = ImageOps.expand(
            crop,
            border=30,
            fill=255,
        )

        character_path = (
            character_dir
            / f"character_{index:02d}.png"
        )
        crop.save(character_path)

        width, height = crop.size

        results = _reader.recognize(
            str(character_path),
            horizontal_list=[
                [0, width, 0, height]
            ],
            free_list=[],
            decoder="beamsearch",
            beamWidth=10,
            batch_size=1,
            workers=0,
            allowlist=CHAR_ALLOWLIST,
            detail=1,
            paragraph=False,
            contrast_ths=0.05,
            adjust_contrast=0.7,
        )

        if not results:
            return "", 0.0

        best = max(
            results,
            key=lambda item: float(item[2]),
        )

        text = str(best[1]).strip()
        confidence = float(best[2])

        if not text:
            return "", 0.0

        character = text[0]
        characters.append(character)
        confidences.append(confidence)

        print(
            f"  символ {index}: "
            f"{character!r}, "
            f"впевненість: {confidence:.3f}"
        )

    if len(characters) != len(ranges):
        return "", 0.0

    return (
        "".join(characters),
        sum(confidences) / len(confidences),
    )


def recognize_easyocr(
    image_path,
    prepared_path=None,
):
    global _reader

    if _reader is None:
        print("авантаження EasyOCR...")

        _reader = easyocr.Reader(
            ["uk", "en"],
            gpu=False,
            verbose=False,
        )

    print("апуск EasyOCR...")
    candidates = []

    detected = _reader.readtext(
        str(image_path),
        detail=1,
        paragraph=False,
        decoder="beamsearch",
        allowlist=ALLOWLIST,
        contrast_ths=0.05,
        adjust_contrast=0.7,
        text_threshold=0.3,
        low_text=0.2,
        link_threshold=0.2,
        mag_ratio=2.0,
    )

    add_candidates(
        detected,
        "детектор",
        candidates,
    )

    character_text = ""
    character_confidence = 0.0

    if prepared_path is not None:
        prepared_path = Path(prepared_path)

        if prepared_path.exists():
            with Image.open(prepared_path) as image:
                width, height = image.size

            direct = _reader.recognize(
                str(prepared_path),
                horizontal_list=[
                    [0, width, 0, height]
                ],
                free_list=[],
                decoder="beamsearch",
                beamWidth=10,
                batch_size=1,
                workers=0,
                allowlist=ALLOWLIST,
                detail=1,
                paragraph=False,
                contrast_ths=0.05,
                adjust_contrast=0.7,
            )

            add_candidates(
                direct,
                "весь рядок",
                candidates,
            )

            (
                character_text,
                character_confidence,
            ) = recognize_characters(
                prepared_path
            )

            if character_text:
                print(
                    f"  по символах: "
                    f"{character_text!r}, "
                    f"середня впевненість: "
                    f"{character_confidence:.3f}"
                )

    if (
        len(character_text) >= 2
        and character_confidence >= 0.20
    ):
        print(
            "брано: розпізнавання "
            "по окремих символах"
        )
        return character_text

    if not candidates:
        return ""

    confidence, text, method = max(
        candidates,
        key=lambda item: item[0],
    )

    print(
        f"брано: {method}, "
        f"впевненість: {confidence:.3f}"
    )

    return text
