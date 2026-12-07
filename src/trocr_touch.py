import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_ROOT = (
    PROJECT_DIR
    / ".hf_cache"
    / "hub"
    / "models--cyrillic-trocr--trocr-ukrainian-handwritten"
    / "snapshots"
)

_processor = None
_model = None


class RecognitionResult(str):
    """Рядок розпізнавання з оцінкою впевненості TrOCR."""

    def __new__(cls, text, confidence=None):
        result = super().__new__(cls, text)
        result.confidence = confidence
        return result


def find_model_directory():
    snapshots = sorted(
        path
        for path in MODEL_ROOT.glob("*")
        if path.is_dir()
    )

    if not snapshots:
        raise FileNotFoundError(
            f"Не знайдено TrOCR у {MODEL_ROOT}"
        )

    return snapshots[-1]


def load_trocr():
    global _processor, _model

    if _processor is not None:
        return _processor, _model

    model_directory = find_model_directory()

    print("Завантаження української TrOCR...")
    print("Модель:", model_directory)

    _processor = TrOCRProcessor.from_pretrained(
        model_directory,
        local_files_only=True,
    )

    _model = VisionEncoderDecoderModel.from_pretrained(
        model_directory,
        local_files_only=True,
    )

    _model.to("cpu")
    _model.eval()

    torch.set_num_threads(min(4, torch.get_num_threads()))

    print("TrOCR готова до роботи на CPU.")
    return _processor, _model


def prepare_image(image_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    # TrOCR краще працює з темним текстом на світлому фоні.
    grayscale = ImageOps.grayscale(image)
    grayscale = ImageOps.autocontrast(grayscale)

    return grayscale.convert("RGB")


def recognize_trocr(image_path):
    processor, model = load_trocr()
    image = prepare_image(image_path)

    pixel_values = processor(
        images=image,
        return_tensors="pt",
    ).pixel_values

    with torch.inference_mode():
        generated = model.generate(
            pixel_values,
            max_length=32,
            num_beams=4,
            early_stopping=True,
            return_dict_in_generate=True,
            output_scores=True,
        )

    text = processor.batch_decode(
        generated.sequences,
        skip_special_tokens=True,
    )[0].strip()

    confidence = None

    if generated.scores:
        transition_scores = (
            model.compute_transition_scores(
                generated.sequences,
                generated.scores,
                generated.beam_indices,
                normalize_logits=True,
            )[0]
        )

        generated_tokens = generated.sequences[
            0,
            -len(transition_scores):,
        ]

        special_ids = {
            token_id
            for token_id in (
                model.config.decoder_start_token_id,
                model.config.eos_token_id,
                model.config.pad_token_id,
            )
            if token_id is not None
        }

        valid_scores = [
            score
            for token, score in zip(
                generated_tokens,
                transition_scores,
            )
            if int(token) not in special_ids
            and torch.isfinite(score)
        ]

        if valid_scores:
            valid_scores = torch.stack(valid_scores)

            confidence = float(
                torch.exp(valid_scores.mean())
                .clamp(0, 1)
                .item()
                * 100
            )

    return RecognitionResult(
        text,
        confidence,
    )



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        required=True,
        help="Зображення рукописного слова",
    )
    arguments = parser.parse_args()

    image_path = Path(arguments.image)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Зображення не знайдено: {image_path}"
        )

    result = recognize_trocr(image_path)

    print()
    print("Результат TrOCR:")
    print(result or "[текст не знайдено]")

    if result.confidence is not None:
        print(f"Впевненість: {result.confidence:.1f}%")


if __name__ == "__main__":
    main()
