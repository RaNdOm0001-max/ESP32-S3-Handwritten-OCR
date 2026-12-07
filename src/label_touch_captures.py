"""Quickly transcribe saved ESP32 drawings into a reviewed CSV for OCR tests.

Run from the project root: python src/label_touch_captures.py --limit 25
Enter saves a word; Skip leaves the image unlabeled. Existing entries are kept.
"""

import argparse
import csv
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
HISTORY = PROJECT / "results" / "touch_capture" / "history"
OUTPUT = PROJECT / "dataset" / "touch_labels_reviewed.csv"
KNOWN = {
    "20261203_180031_drawing.png": "РОБОТ",
    "20261203_180159_drawing.png": "БРАТ",
    "20261203_180309_drawing.png": "ГУРТ",
}


def load_existing():
    if not OUTPUT.exists():
        return {}
    with OUTPUT.open("r", encoding="utf-8-sig", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            if row.get("image") and row.get("text"):
                result[row["image"]] = row["text"]
        return result


def save_rows(rows):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUTPUT.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image", "text"))
        for name, text in sorted(rows.items()):
            writer.writerow((f"results/touch_capture/history/{name}", text))
    temp.replace(OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=25,
                        help="Maximum number of unreviewed images to display")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    images = sorted(HISTORY.glob("*_drawing.png"), reverse=True)
    if not images:
        parser.error(f"No ESP32 images found in {HISTORY}")

    rows = load_existing()
    for name, text in KNOWN.items():
        if (HISTORY / name).is_file():
            rows.setdefault(f"results/touch_capture/history/{name}", text)
    save_rows(rows)
    pending = [p for p in images if f"results/touch_capture/history/{p.name}" not in rows]
    pending = pending[:args.limit]
    if not pending:
        print(f"No unreviewed images. Saved {len(rows)} labels in {OUTPUT}")
        return

    import tkinter as tk
    from tkinter import messagebox
    from PIL import Image, ImageTk

    window = tk.Tk()
    window.title("ESP32 — підписування збережених знімків")
    window.geometry("760x660")
    headline = tk.Label(window, text="", font=("Segoe UI", 12))
    headline.pack(pady=10)
    preview = tk.Label(window)
    preview.pack(pady=8)
    tk.Label(window, text="Що справді було написано? Enter — зберегти, кнопка — пропустити",
             font=("Segoe UI", 11)).pack(pady=5)
    answer = tk.Entry(window, font=("Segoe UI", 20), justify="center")
    answer.pack(fill="x", padx=40, pady=8)
    counter = {"index": 0, "saved": 0}

    def show():
        if counter["index"] >= len(pending):
            messagebox.showinfo("Готово", f"Додано {counter['saved']} підписів. Усього {len(rows)}.\n{OUTPUT}")
            window.destroy()
            return
        path = pending[counter["index"]]
        headline.config(text=f"{counter['index'] + 1}/{len(pending)} — {path.name}")
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((700, 470))
            photo = ImageTk.PhotoImage(image.resize((image.width * 2, image.height * 2)))
        preview.config(image=photo)
        preview.image = photo
        answer.delete(0, tk.END)
        answer.focus_set()

    def save(event=None):
        value = answer.get().strip()
        if not value:
            return
        path = pending[counter["index"]]
        rows[f"results/touch_capture/history/{path.name}"] = value
        save_rows(rows)
        counter["saved"] += 1
        counter["index"] += 1
        show()

    def skip():
        counter["index"] += 1
        show()

    controls = tk.Frame(window)
    controls.pack(pady=8)
    tk.Button(controls, text="Зберегти (Enter)", command=save, width=20).pack(side="left", padx=8)
    tk.Button(controls, text="Пропустити", command=skip, width=20).pack(side="left", padx=8)
    window.bind("<Return>", save)
    show()
    window.mainloop()
    print(f"Reviewed labels: {len(rows)}. Saved in {OUTPUT}")


if __name__ == "__main__":
    main()
