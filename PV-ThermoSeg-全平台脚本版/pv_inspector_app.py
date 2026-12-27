"""
PV-ThermoSeg Cross-Platform Desktop Software Launcher (Windows & Linux).
Starts the embedded local inference server and opens the GUI in native desktop App Mode
(Edge/Chrome standalone window without browser tabs/address bar).
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

APP_ROOT = Path(sys._MEIPASS) if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS") else Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def _configure_windows_console_and_dlls() -> None:
    if platform.system() != "Windows":
        return
    # Ensure crisp UTF-8 Chinese display in Windows Console
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
        ctypes.windll.kernel32.SetConsoleTitleW("光伏无人机红外巡检智能诊断软件 - PV-ThermoSeg")
    except Exception:
        pass
    # Register embedded runtime & onnxruntime DLL folders cleanly for Python 3.8+ on Windows
    if hasattr(os, "add_dll_directory"):
        candidates = [
            Path(sys.executable).resolve().parent,
            Path(sys.executable).resolve().parent / "Lib" / "site-packages" / "onnxruntime" / "capi",
            Path(sys.executable).resolve().parent / "Lib" / "site-packages" / "cv2",
        ]
        for d in candidates:
            if d.exists():
                try:
                    os.add_dll_directory(str(d))
                except Exception:
                    pass


def _find_free_port(preferred: int = 8000, host: str = "127.0.0.1") -> int:
    for port in (preferred, *range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _has_gui_display() -> bool:
    if platform.system() in ("Windows", "Darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _launch_desktop_window(url: str) -> None:
    """Open URL as a standalone desktop window using Edge/Chrome --app mode, else default browser."""
    if not _has_gui_display():
        print(f"[PV-ThermoSeg] 检测到无图形界面终端，请在本地浏览器访问：{url}", flush=True)
        return

    sys_name = platform.system()
    browser_candidates = []
    if sys_name == "Windows":
        pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        local_app = os.environ.get("LOCALAPPDATA", "")
        browser_candidates = [
            Path(pf86) / "Microsoft/Edge/Application/msedge.exe",
            Path(pf) / "Microsoft/Edge/Application/msedge.exe",
            Path(pf) / "Google/Chrome/Application/chrome.exe",
            Path(pf86) / "Google/Chrome/Application/chrome.exe",
            Path(local_app) / "Google/Chrome/Application/chrome.exe",
        ]
    else:
        for cmd in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "microsoft-edge-stable"):
            found = shutil.which(cmd)
            if found:
                browser_candidates.append(Path(found))

    for exe in browser_candidates:
        if exe and Path(exe).exists():
            try:
                subprocess.Popen(
                    [str(exe), f"--app={url}", "--window-size=1380,860"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                print(f"[PV-ThermoSeg] 已自动打开软件桌面窗口：{url}", flush=True)
                return
            except Exception:
                continue

    try:
        webbrowser.open(url)
        print(f"[PV-ThermoSeg] 已在默认浏览器打开：{url}", flush=True)
    except Exception:
        print(f"[PV-ThermoSeg] 请手动在浏览器打开：{url}", flush=True)


def _wait_and_open(url: str, health_url: str, open_browser: bool) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(60):
        try:
            with opener.open(health_url, timeout=0.6) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    if open_browser:
        _launch_desktop_window(url)


def main() -> None:
    _configure_windows_console_and_dlls()

    parser = argparse.ArgumentParser(description="PV-ThermoSeg 光伏无人机红外巡检智能诊断软件")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (局域网共享可设为 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="服务端口 (默认 8000，被占用时自动顺延)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="推理设备")
    parser.add_argument("--no-browser", action="store_true", help="仅启动服务，不自动弹窗")
    args = parser.parse_args()

    if args.device == "cpu":
        os.environ["PV_DEVICE"] = "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif args.device == "cuda":
        os.environ["PV_DEVICE"] = "0"

    port = _find_free_port(args.port, "127.0.0.1" if args.host == "0.0.0.0" else args.host)
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "127.0.0.1") else args.host
    url = f"http://{display_host}:{port}"
    health_url = f"http://127.0.0.1:{port}/health"

    print("================================================================", flush=True)
    print("  光伏无人机红外巡检智能诊断软件 (PV-ThermoSeg v2.2)", flush=True)
    print(f"  运行平台：{platform.system()} ({platform.machine()})", flush=True)
    print(f"  软件地址：{url}", flush=True)
    print("  提示：使用软件期间请保持本窗口开启；关闭本窗口即可完全退出软件。", flush=True)
    print("================================================================", flush=True)

    try:
        if not args.no_browser:
            t = threading.Thread(target=_wait_and_open, args=(url, health_url, True), daemon=True)
            t.start()

        import uvicorn
        from Detect_API.endpoint import app

        uvicorn.run(app, host=args.host, port=port, log_level="warning")
    except KeyboardInterrupt:
        print("\n[PV-ThermoSeg] 软件已安全退出。", flush=True)
    except Exception:
        print("\n[PV-ThermoSeg] 启动遇到异常：", flush=True)
        traceback.print_exc()
        if platform.system() == "Windows":
            input("\n按回车键关闭窗口...")
        sys.exit(1)


if __name__ == "__main__":
    main()
