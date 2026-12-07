"""Local browser dashboard for the existing ESP32-S3 RGB565 capture loop.

Run: .\\.venv\\Scripts\\python.exe .\\src\\web_dashboard.py --port COM3
Only the local computer can reach the dashboard (127.0.0.1).
"""

import argparse
import json
import re
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from run_touch_capture import (
    HISTORY_DIR,
    LATEST_IMAGE_PATH,
    RESULTS_DIR,
    capture_once,
    wait_for_capture_request,
)
from touch_ocr_trocr import PREPARED_IMAGE, warm_up


ROOT = Path(__file__).resolve().parent.parent
PAGE_PATH = Path(__file__).resolve().parent / "web_dashboard" / "index.html"


class DashboardState:
    def __init__(self, port, demo=False):
        self.lock = threading.Lock()
        self.data = {
            "stage": "demo" if demo else "disconnected",
            "message": "Режим перегляду: підключення до плати не запущено" if demo
                       else "Виберіть COM-порт і натисніть «Підключити».",
            "connected": False,
            "session_active": False,
            "port": port,
            "capture_source": "previous" if LATEST_IMAGE_PATH.exists() else None,
            "image_version": 1 if LATEST_IMAGE_PATH.exists() else 0,
            "prepared_version": 0,
            "time": None,
            "size": None,
            "trocr": None,
            "crnn": None,
            "history": [],
        }

    def update(self, **values):
        with self.lock:
            self.data.update(values)

    def capture(self, result, elapsed_ms, crnn):
        at = datetime.now().astimezone().isoformat(timespec="seconds")
        trocr = {
            "text": result["text"],
            "confidence": result["confidence"],
            "error": result["ocr_error"],
            "elapsed_ms": elapsed_ms,
        }
        entry = {"time": at, "text": result["text"], "error": result["ocr_error"]}
        with self.lock:
            self.data.update(
                stage="error" if result["ocr_error"] else "ready",
                message="OCR не завершився; кадр збережено" if result["ocr_error"]
                        else "Результат оновлено. Можна писати наступний напис.",
                capture_source="live",
                image_version=self.data["image_version"] + 1,
                prepared_version=self.data["prepared_version"] + 1
                                 if not result["ocr_error"] else self.data["prepared_version"],
                time=at,
                size=f'{result["width"]} × {result["height"]}',
                trocr=trocr,
                crnn=crnn,
                history=([entry] + self.data["history"])[:6],
            )

    def snapshot(self):
        with self.lock:
            return {**self.data, "history": [*self.data["history"]]}


class BrowserPresence:
    """Track dashboard tabs so a new board capture can reopen a closed page."""

    def __init__(self, url):
        self.url = url
        self.lock = threading.Lock()
        self.tabs = {}
        self.last_open = 0

    def heartbeat(self, tab_id):
        if not isinstance(tab_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{8,80}", tab_id):
            return False
        with self.lock:
            self.tabs[tab_id] = time.monotonic()
        return True

    def leave(self, tab_id):
        with self.lock:
            self.tabs.pop(tab_id, None)

    def ensure_open(self):
        now = time.monotonic()
        with self.lock:
            self.tabs = {key: seen for key, seen in self.tabs.items() if now - seen < 10}
            if self.tabs or now - self.last_open < 8:
                return False
            self.last_open = now
        webbrowser.open(self.url, new=2)
        return True

    def on_new_capture(self):
        self.ensure_open()
        # If a closing tab could not send its goodbye, its heartbeat expires.
        timer = threading.Timer(10.5, self.ensure_open)
        timer.daemon = True
        timer.start()


class SessionController:
    def __init__(self, state, baud, compare_crnn, crnn_path, demo=False,
                 browser_presence=None):
        self.state = state
        self.baud = baud
        self.compare_crnn = compare_crnn
        self.crnn_path = crnn_path
        self.demo = demo
        self.browser_presence = browser_presence
        self.lock = threading.Lock()
        self.thread = None
        self.ocr_thread = None
        self.connection = None
        self.stop_event = None

    def connect(self, port):
        port = str(port).strip().upper()
        if not re.fullmatch(r"COM[1-9][0-9]{0,2}", port):
            return False, "Укажіть порт на зразок COM3."
        with self.lock:
            if self.demo:
                return False, "Режим перегляду не підключається до плати."
            if self.thread is not None and self.thread.is_alive():
                return False, "З'єднання вже працює або ще завершується."
            if self.ocr_thread is not None and self.ocr_thread.is_alive():
                return False, "Дочекайтеся завершення розпізнавання PNG."
            self.stop_event = threading.Event()
            self.state.update(port=port, stage="loading", connected=False,
                              session_active=True,
                              message="Підготовка моделей…")
            self.thread = threading.Thread(target=self._run,
                                           args=(port, self.stop_event), daemon=True)
            self.thread.start()
        return True, f"Підключення до {port} розпочато."

    def disconnect(self):
        with self.lock:
            if self.demo:
                return False, "Режим перегляду не використовує COM-порт."
            if self.stop_event is not None:
                self.stop_event.set()
            connection = self.connection
            self.state.update(stage="disconnecting", connected=False,
                              message="Від'єднання від плати…")
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass
        if self.thread is None or not self.thread.is_alive():
            self.state.update(stage="disconnected", connected=False,
                              session_active=False,
                              message="Плату від'єднано. Можна вибрати порт знову.")
        return True, "Від'єднання розпочато."

    def set_connection(self, connection):
        with self.lock:
            self.connection = connection

    def reprocess(self):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return False, "Для повторного OCR спочатку від'єднайте плату на сторінці."
            if self.ocr_thread is not None and self.ocr_thread.is_alive():
                return False, "Розпізнавання вже триває."
            if not LATEST_IMAGE_PATH.is_file():
                return False, "Спершу отримайте кадр із плати."
            self.state.update(stage="processing", message="Повторне розпізнавання збереженого PNG…")
            self.ocr_thread = threading.Thread(target=self._reprocess_worker, daemon=True)
            self.ocr_thread.start()
        return True, "Повторне розпізнавання запущено."

    def _reprocess_worker(self):
        started = time.perf_counter()
        try:
            from touch_ocr_trocr import recognize_touch
            result = recognize_touch(LATEST_IMAGE_PATH, show_viewer=False)
            trocr = {"text": str(result), "confidence": getattr(result, "confidence", None),
                     "error": None, "repeat": True,
                     "elapsed_ms": round((time.perf_counter() - started) * 1000)}
            crnn = None
            if self.compare_crnn:
                try:
                    from crnn_live import CRNNRunner
                    text, duration = CRNNRunner(self.crnn_path).recognize(LATEST_IMAGE_PATH)
                    crnn = {"text": text, "error": None, "elapsed_ms": duration,
                            "checkpoint": self.crnn_path.name}
                except Exception as error:
                    crnn = {"text": None, "error": str(error), "elapsed_ms": None}
            at = datetime.now().astimezone().isoformat(timespec="seconds")
            with self.state.lock:
                previous = self.state.data
                previous.update(stage="disconnected", message="PNG розпізнано повторно. Плату можна підключити.",
                                trocr=trocr, crnn=crnn,
                                prepared_version=previous["prepared_version"] + 1,
                                history=([{"time": at, "text": str(result), "error": None,
                                           "repeat": True}] + previous["history"])[:6])
        except Exception as error:
            self.state.update(stage="error", message=f"Помилка повторного OCR: {error}",
                              trocr={"text": None, "confidence": None,
                                     "error": f"{type(error).__name__}: {error}",
                                     "elapsed_ms": round((time.perf_counter() - started) * 1000)})

    def _run(self, port, stop_event):
        try:
            capture_worker(self, port, stop_event)
        except Exception as error:
            if not stop_event.is_set():
                self.state.update(stage="error", connected=False,
                                  message=f"Помилка запуску: {type(error).__name__}: {error}")
        finally:
            self.set_connection(None)
            self.state.update(connected=False, session_active=False)


def capture_worker(controller, port, stop_event):
    state = controller.state
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import serial
    except ImportError:
        state.update(stage="error", session_active=False,
                     message="Не встановлено pyserial. Виконайте pip install pyserial")
        return

    crnn_runner = None
    crnn_error = None
    try:
        state.update(stage="loading", message="Завантаження української TrOCR на CPU…")
        try:
            warm_up()
        except Exception as error:
            if not stop_event.is_set():
                state.update(stage="error", message=f"TrOCR недоступна: {type(error).__name__}: {error}")

        if controller.compare_crnn and not stop_event.is_set():
            try:
                from crnn_live import CRNNRunner
                crnn_runner = CRNNRunner(controller.crnn_path)
            except Exception as error:
                crnn_error = f"{type(error).__name__}: {error}"

        while not stop_event.is_set():
            try:
                state.update(stage="connecting", connected=False,
                             message=f"Підключення до {port}…")
                with serial.Serial(port, controller.baud, timeout=1,
                                   write_timeout=15) as connection:
                    controller.set_connection(connection)
                    if stop_event.wait(2):
                        break  # ESP32 resets when a serial port is opened.
                    while not stop_event.is_set():
                        state.update(stage="waiting", connected=True,
                                     message="Напишіть на TFT і натисніть OCR на платі")
                        if not wait_for_capture_request(connection, stop_event):
                            break
                        if controller.browser_presence is not None:
                            controller.browser_presence.on_new_capture()
                        state.update(stage="receiving", message="Отримання кадру й розпізнавання…")
                        started = time.perf_counter()
                        try:
                            result = capture_once(connection, open_preview=False,
                                                  show_viewer=False)
                            elapsed_ms = round((time.perf_counter() - started) * 1000)
                            crnn = None
                            if controller.compare_crnn:
                                if crnn_runner is None:
                                    crnn = {"text": None, "error": crnn_error,
                                            "elapsed_ms": None}
                                else:
                                    try:
                                        text, duration = crnn_runner.recognize(result["image_path"])
                                        crnn = {"text": text, "error": None,
                                                "elapsed_ms": duration,
                                                "checkpoint": controller.crnn_path.name}
                                    except Exception as error:
                                        crnn = {"text": None, "error": str(error),
                                                "elapsed_ms": None}
                            if not stop_event.is_set():
                                state.capture(result, elapsed_ms, crnn)
                                if controller.browser_presence is not None:
                                    controller.browser_presence.ensure_open()
                        except serial.SerialException:
                            raise
                        except Exception as error:
                            if not stop_event.is_set():
                                state.update(stage="error", message=f"Помилка кадру: {error}")
            except (serial.SerialException, OSError) as error:
                if not stop_event.is_set():
                    state.update(stage="disconnected", connected=False,
                                 message=f"{port} недоступний: {error}. Повтор через 3 с…")
                    stop_event.wait(3)
            finally:
                controller.set_connection(None)
    finally:
        if stop_event.is_set():
            state.update(stage="disconnected", connected=False,
                         session_active=False,
                         message="Плату від'єднано. Можна підключити знову.")


def make_handler(state, controller, http_port, browser_presence=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.respond(PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self.respond(json.dumps(state.snapshot(), ensure_ascii=False).encode("utf-8"),
                             "application/json; charset=utf-8")
            elif path == "/api/ports":
                try:
                    from serial.tools import list_ports
                    ports = [{"device": item.device, "description": item.description}
                             for item in list_ports.comports()]
                except ImportError:
                    ports = []
                self.respond_json({"ports": ports})
            elif path == "/image/latest" and LATEST_IMAGE_PATH.is_file():
                self.respond(LATEST_IMAGE_PATH.read_bytes(), "image/png")
            elif path == "/image/prepared" and PREPARED_IMAGE.is_file():
                self.respond(PREPARED_IMAGE.read_bytes(), "image/png")
            else:
                self.respond(b"Not found", "text/plain; charset=utf-8", 404)

        def do_POST(self):
            path = urlsplit(self.path).path
            origin = self.headers.get("Origin")
            allowed_origins = {f"http://127.0.0.1:{http_port}",
                               f"http://localhost:{http_port}"}
            if origin is not None and origin not in allowed_origins:
                self.respond_json({"error": "Недозволене джерело запиту"}, 403)
                return
            if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json" \
                    or self.headers.get("X-Requested-With") != "OCR-Dashboard":
                self.respond_json({"error": "Очікується запит із вебекрана"}, 415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 1024:
                    raise ValueError
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, json.JSONDecodeError):
                self.respond_json({"error": "Неправильні дані запиту"}, 400)
                return
            if path == "/api/connect":
                ok, message = controller.connect(body.get("port", ""))
            elif path == "/api/disconnect":
                ok, message = controller.disconnect()
            elif path == "/api/reprocess":
                ok, message = controller.reprocess()
            elif path == "/api/presence" and browser_presence is not None:
                ok = browser_presence.heartbeat(body.get("tab", ""))
                message = "Вкладку зареєстровано" if ok else "Неправильний код вкладки"
            elif path == "/api/leave" and browser_presence is not None:
                browser_presence.leave(body.get("tab", ""))
                ok, message = True, "Вкладку закрито"
            else:
                self.respond_json({"error": "Невідома команда"}, 404)
                return
            self.respond_json({"ok": ok, "message": message}, 200 if ok else 409)

        def respond_json(self, data, status=200):
            self.respond(json.dumps(data, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8", status)

        def respond(self, content, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'; img-src 'self' data:")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            if not self.path.startswith(("/api/state", "/api/ports", "/api/presence", "/api/leave")):
                super().log_message(format, *args)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Локальний вебекран ESP32-S3 OCR")
    parser.add_argument("--port", default="COM3", help="COM-порт плати")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--http-port", type=int, default=8765)
    parser.add_argument("--compare-crnn", action="store_true",
                        help="Додатково показати CRNN на тому самому кадрі")
    parser.add_argument("--crnn-model", type=Path,
                        default=ROOT / "models" / "ukrainian_crnn.pth")
    parser.add_argument("--demo", action="store_true",
                        help="Показати екран з останнім PNG без підключення до плати")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    checkpoint = args.crnn_model
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    state = DashboardState(args.port, demo=args.demo)
    url = f"http://127.0.0.1:{args.http_port}/"
    browser_presence = BrowserPresence(url)
    controller = SessionController(state, args.baud, args.compare_crnn,
                                   checkpoint, demo=args.demo,
                                   browser_presence=browser_presence)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.http_port),
                                     make_handler(state, controller, args.http_port,
                                                  browser_presence))
    except OSError as error:
        parser.error(f"Не вдалося відкрити порт {args.http_port}: {error}")

    print("Вебекран:", url)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\nВебекран зупинено.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
