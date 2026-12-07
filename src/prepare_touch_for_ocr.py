import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scale", type=int, default=4)
    arguments = parser.parse_args()

    source = Path(arguments.image)
    output = Path(arguments.output)

    with Image.open(source) as image:
        rgb = np.asarray(
            image.convert("RGB"),
            dtype=np.int16,
        )

    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]

    mask = (
        (blue > 90)
        & ((blue - red) > 35)
        & ((blue - green) > 20)
    )

    rows, columns = np.where(mask)

    if len(rows) < 20:
        raise RuntimeError(
            "На зображенні не знайдено синіх ліній."
        )

    margin = 12
    left = max(0, int(columns.min()) - margin)
    right = min(mask.shape[1], int(columns.max()) + margin + 1)
    top = max(0, int(rows.min()) - margin)
    bottom = min(mask.shape[0], int(rows.max()) + margin + 1)

    cropped = mask[top:bottom, left:right]

    prepared = np.full(
        cropped.shape,
        255,
        dtype=np.uint8,
    )
    prepared[cropped] = 0

    prepared_image = Image.fromarray(
        prepared,
        mode="L",
    )

    prepared_image = prepared_image.resize(
        (
            prepared_image.width * arguments.scale,
            prepared_image.height * arguments.scale,
        ),
        Image.Resampling.LANCZOS,
    )

    prepared_image = ImageOps.expand(
        prepared_image,
        border=40,
        fill=255,
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    prepared_image.save(output)

    print("Вхід:", source)
    print("Синіх пікселів:", len(rows))
    print("Розмір:", prepared_image.size)
    print("Збережено:", output)


if __name__ == "__main__":
    main()
