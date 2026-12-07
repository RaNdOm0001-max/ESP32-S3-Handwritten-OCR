import json
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk


PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_PATH = (
    PROJECT_DIR
    / "results"
    / "touch_ocr"
    / "viewer_state.json"
)

BACKGROUND = "#0b1020"
PANEL = "#151b2b"
BORDER = "#26334d"
PRIMARY = "#f8fafc"
SECONDARY = "#94a3b8"
ACCENT = "#22d3ee"
SUCCESS = "#4ade80"
WARNING = "#facc15"
DANGER = "#fb7185"

last_modified = None
original_photo = None
prepared_photo = None


def confidence_style(confidence):
    if confidence >= 80:
        return SUCCESS, "висока"

    if confidence >= 50:
        return WARNING, "середня"

    return DANGER, "низька"


def show_confidence(value):
    confidence_bar.delete("all")

    if value is None:
        confidence_text.configure(
            text="Впевненість: не надано",
            foreground=SECONDARY,
        )
        return

    try:
        confidence = max(
            0.0,
            min(100.0, float(value)),
        )
    except (TypeError, ValueError):
        confidence_text.configure(
            text="Впевненість: невідомо",
            foreground=SECONDARY,
        )
        return

    color, level = confidence_style(confidence)
    confidence_text.configure(
        text=(
            f"Впевненість: {confidence:.1f}%"
            f"  •  {level}"
        ),
        foreground=color,
    )

    confidence_bar.update_idletasks()
    width = max(1, confidence_bar.winfo_width())
    height = max(1, confidence_bar.winfo_height())
    filled_width = round(width * confidence / 100)

    confidence_bar.create_rectangle(
        0,
        0,
        width,
        height,
        fill=BORDER,
        outline="",
    )
    confidence_bar.create_rectangle(
        0,
        0,
        filled_width,
        height,
        fill=color,
        outline="",
    )


def make_preview(image_path, size):
    path = Path(image_path)

    if not path.exists():
        return None

    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail(
            size,
            Image.Resampling.LANCZOS,
        )

    canvas = Image.new(
        "RGB",
        size,
        PANEL,
    )

    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))

    return ImageTk.PhotoImage(canvas)


def refresh():
    global last_modified
    global original_photo
    global prepared_photo

    try:
        if STATE_PATH.exists():
            modified = STATE_PATH.stat().st_mtime_ns

            if modified != last_modified:
                state = json.loads(
                    STATE_PATH.read_text(
                        encoding="utf-8",
                    )
                )

                last_modified = modified

                original_photo = make_preview(
                    state["original_image"],
                    (420, 280),
                )

                prepared_photo = make_preview(
                    state["prepared_image"],
                    (420, 280),
                )

                if original_photo:
                    original_image.configure(
                        image=original_photo,
                        text="",
                    )

                if prepared_photo:
                    prepared_image.configure(
                        image=prepared_photo,
                        text="",
                    )

                recognized_text.configure(
                    text=(
                        state.get("text")
                        or "[Текст не знайдено]"
                    )
                )

                engine_name.configure(
                    text=(
                        "Модель: "
                        + (
                            state.get("engine")
                            or "не визначено"
                        )
                    )
                )

                show_confidence(
                    state.get("confidence")
                )

                status.configure(
                    text="● Результат оновлено",
                    foreground=SUCCESS,
                )

    except Exception as error:
        status.configure(
            text=f"Помилка оновлення: {error}",
            foreground="#fb7185",
        )

    root.after(400, refresh)


root = tk.Tk()
root.title("ESP32-S3 OCR — розпізнавання")
root.geometry("980x700")
root.minsize(820, 590)
root.configure(background=BACKGROUND)

header = tk.Frame(
    root,
    background=BACKGROUND,
)
header.pack(
    fill="x",
    padx=28,
    pady=(22, 12),
)

title = tk.Label(
    header,
    text="ESP32-S3 OCR",
    font=("Segoe UI", 24, "bold"),
    foreground=PRIMARY,
    background=BACKGROUND,
)
title.pack(side="left")

status = tk.Label(
    header,
    text="● Очікування зображення",
    font=("Segoe UI", 11),
    foreground=SECONDARY,
    background=BACKGROUND,
)
status.pack(side="right", pady=10)

images_frame = tk.Frame(
    root,
    background=BACKGROUND,
)
images_frame.pack(
    fill="both",
    expand=True,
    padx=24,
)

left_panel = tk.Frame(
    images_frame,
    background=PANEL,
    highlightbackground=BORDER,
    highlightthickness=1,
)
left_panel.pack(
    side="left",
    fill="both",
    expand=True,
    padx=(0, 8),
)

right_panel = tk.Frame(
    images_frame,
    background=PANEL,
    highlightbackground=BORDER,
    highlightthickness=1,
)
right_panel.pack(
    side="left",
    fill="both",
    expand=True,
    padx=(8, 0),
)

tk.Label(
    left_panel,
    text="Напис із дисплея ESP32",
    font=("Segoe UI", 12, "bold"),
    foreground=PRIMARY,
    background=PANEL,
).pack(pady=(15, 8))

original_image = tk.Label(
    left_panel,
    text="Очікування...",
    font=("Segoe UI", 12),
    foreground=SECONDARY,
    background=PANEL,
)
original_image.pack(
    fill="both",
    expand=True,
    padx=12,
    pady=(0, 12),
)

tk.Label(
    right_panel,
    text="Підготовлене для OCR",
    font=("Segoe UI", 12, "bold"),
    foreground=PRIMARY,
    background=PANEL,
).pack(pady=(15, 8))

prepared_image = tk.Label(
    right_panel,
    text="Очікування...",
    font=("Segoe UI", 12),
    foreground=SECONDARY,
    background=PANEL,
)
prepared_image.pack(
    fill="both",
    expand=True,
    padx=12,
    pady=(0, 12),
)

result_panel = tk.Frame(
    root,
    background=PANEL,
    highlightbackground=ACCENT,
    highlightthickness=1,
)
result_panel.pack(
    fill="x",
    padx=24,
    pady=18,
)

tk.Label(
    result_panel,
    text="РОЗПІЗНАНИЙ ТЕКСТ",
    font=("Segoe UI", 10, "bold"),
    foreground=ACCENT,
    background=PANEL,
).pack(pady=(14, 3))

recognized_text = tk.Label(
    result_panel,
    text="Очікування...",
    font=("Segoe UI", 28, "bold"),
    foreground=PRIMARY,
    background=PANEL,
    wraplength=880,
)
recognized_text.pack(padx=20, pady=3)

engine_name = tk.Label(
    result_panel,
    text="Модель: очікування",
    font=("Segoe UI", 11),
    foreground=SECONDARY,
    background=PANEL,
)
engine_name.pack(pady=(2, 14))

confidence_text = tk.Label(
    result_panel,
    text="Впевненість: очікування",
    font=("Segoe UI", 11, "bold"),
    foreground=SECONDARY,
    background=PANEL,
)
confidence_text.pack(pady=(0, 6))

confidence_bar = tk.Canvas(
    result_panel,
    height=10,
    background=BORDER,
    highlightthickness=0,
)
confidence_bar.pack(
    fill="x",
    padx=80,
    pady=(0, 16),
)

root.after(100, refresh)
root.mainloop()
