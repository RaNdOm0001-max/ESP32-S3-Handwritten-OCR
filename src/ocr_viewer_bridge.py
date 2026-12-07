import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_PATH = (
    PROJECT_DIR
    / "results"
    / "touch_ocr"
    / "viewer_state.json"
)
VIEWER_SCRIPT = (
    PROJECT_DIR
    / "src"
    / "ocr_live_viewer.py"
)

_viewer_process = None


def update_viewer(
    original_image,
    prepared_image,
    text,
    engine,
    confidence=None,
):
    global _viewer_process

    STATE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if confidence is None:
        confidence = getattr(
            text,
            "confidence",
            None,
        )

    if confidence is not None:
        confidence = max(
            0.0,
            min(100.0, float(confidence)),
        )

    state = {
        "original_image": str(
            Path(original_image).resolve()
        ),
        "prepared_image": str(
            Path(prepared_image).resolve()
        ),
        "text": str(text),
        "engine": engine,
        "confidence": confidence,
    }

    temporary_path = STATE_PATH.with_suffix(
        ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            state,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(STATE_PATH)

    if (
        _viewer_process is None
        or _viewer_process.poll() is not None
    ):
        flags = 0

        if os.name == "nt":
            flags = subprocess.CREATE_NO_WINDOW

        _viewer_process = subprocess.Popen(
            [
                sys.executable,
                str(VIEWER_SCRIPT),
            ],
            cwd=PROJECT_DIR,
            creationflags=flags,
        )
