# -*- coding: utf-8 -*-
"""Mở web Churn DSS bằng một cú nhấp (chạy bởi .venv\\Scripts\\pythonw.exe, không có cửa sổ console).

- Nếu web đã chạy (một cổng trong 8000–8010 trả lời /api/ping của app này) -> chỉ mở trình duyệt.
- Ngược lại khởi động uvicorn trong tiến trình này trên cổng trống đầu tiên, đợi sẵn sàng, mở trình duyệt.
- Tự tắt khi không còn tab nào ping trong IDLE_SECONDS; hoặc khi bấm "Tắt web".
"""
import json
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
ROOT = WEB_DIR.parent
HOST = "127.0.0.1"
PORTS = range(8000, 8011)
IDLE_SECONDS = 90      # không có ping trong khoảng này -> tắt
STARTUP_GRACE = 180    # thời gian chờ tab đầu tiên ping sau khi mở trình duyệt
READY_TIMEOUT = 120

os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
# pythonw không có stdout/stderr: ghi mọi log (kể cả uvicorn) vào launcher.log.
_log = open(WEB_DIR / "launcher.log", "a", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr = _log


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}")


def message_box(text):
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, "Churn DSS", 0x10)  # MB_ICONERROR


def ours(port):
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/api/ping", timeout=1.5) as r:
            return json.loads(r.read()).get("app") == "churn-dss"
    except Exception:
        return False


def port_free(port):
    with socket.socket() as s:
        try:
            s.bind((HOST, port))
            return True
        except OSError:
            return False


def find_running():
    return next((p for p in PORTS if ours(p)), None)


def main():
    import ctypes
    # Mutex có tên: lần nhấp thứ hai trong lúc lần đầu đang nạp mô hình không khởi động server thứ hai.
    ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\ChurnDSS_Launcher")
    first_instance = ctypes.windll.kernel32.GetLastError() != 183  # ERROR_ALREADY_EXISTS
    deadline = time.monotonic() + (0 if first_instance else READY_TIMEOUT)
    while True:
        port = find_running()
        if port:
            log(f"Web đã chạy ở cổng {port}; chỉ mở trình duyệt.")
            webbrowser.open(f"http://{HOST}:{port}")
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(1)
    if not first_instance:
        raise RuntimeError("Một lần mở trước vẫn đang khởi động nhưng chưa sẵn sàng.")
    port = next((p for p in PORTS if port_free(p)), None)
    if port is None:
        raise RuntimeError(f"Các cổng {PORTS.start}–{PORTS.stop - 1} đều đang bị chương trình khác dùng.")

    import uvicorn
    from web import server as web_server

    config = uvicorn.Config(web_server.app, host=HOST, port=port, access_log=False, log_level="info")
    srv = uvicorn.Server(config)
    web_server.SHUTDOWN_HOOK["fn"] = lambda: setattr(srv, "should_exit", True)
    errors = []

    def run():
        try:
            srv.run()
        except BaseException as e:  # SystemExit khi bind lỗi
            errors.append(e)
            log(traceback.format_exc())

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + READY_TIMEOUT
    while not srv.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            reason = repr(errors[0]) if errors else "quá thời gian chờ"
            raise RuntimeError(f"Máy chủ không khởi động được ({reason}).")
        time.sleep(0.2)

    url = f"http://{HOST}:{port}"
    log(f"Sẵn sàng tại {url}")
    web_server.LAST_PING["t"] = time.monotonic() + STARTUP_GRACE - IDLE_SECONDS
    webbrowser.open(url)

    while thread.is_alive():
        if time.monotonic() - web_server.LAST_PING["t"] > IDLE_SECONDS and not srv.should_exit:
            log("Không còn tab nào mở; tự tắt.")
            srv.should_exit = True
        thread.join(2)
    log("Đã tắt.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(traceback.format_exc())
        message_box(f"Không mở được web Churn DSS.\n\n{e}\n\nChi tiết: {WEB_DIR / 'launcher.log'}")
        sys.exit(1)
