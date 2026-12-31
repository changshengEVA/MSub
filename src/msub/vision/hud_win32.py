"""Win32 dual-color Vision HUDs: transparent desktop overlay and camera monitor popup window.

Renders:
- Cyan (#38BDF8): smooth gaze center reticle + 1:1 foveal box driven by OculomotorPlant.
- Amber (#F59E0B): cognitive/perceptual gap highlight boxes.
DesktopVisionHUD sets SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE=0x11) so desktop
screenshots never capture the overlay boxes themselves.
CameraMonitorHUD opens a resizable double-buffered preview window rendering the live single-channel
camera monitor feed with the same dual-color overlays; closing [X] stops only the preview window.
"""
from __future__ import annotations

from collections.abc import Sequence
import sys
import threading
import time
from typing import Any

from msub.subsystems.sensory_vision import CognitiveGapRegion
from msub.vision.capture import _clamp_fovea_box
from msub.vision.oculomotor import OculomotorPlant

WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def _rgb(r: int, g: int, b: int) -> int:
    return (r & 0xFF) | ((g & 0xFF) << 8) | ((b & 0xFF) << 16)


def _fit_viewport(cw: int, ch: int, fw: int, fh: int) -> tuple[int, int, int, int]:
    """Compute aspect-ratio-preserving centered viewport (x0, y0, vw, vh) inside (cw, ch)."""
    if cw <= 0 or ch <= 0 or fw <= 0 or fh <= 0:
        return (0, 0, max(1, cw), max(1, ch))
    scale = min(cw / fw, ch / fh)
    vw = max(1, int(round(fw * scale)))
    vh = max(1, int(round(fh * scale)))
    vx0 = (cw - vw) // 2
    vy0 = (ch - vh) // 2
    return (vx0, vy0, vw, vh)


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _LRESULT = ctypes.c_ssize_t
    _WNDPROC = ctypes.WINFUNCTYPE(
        _LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    )

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", _WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class _PAINTSTRUCT(ctypes.Structure):
        _fields_ = [
            ("hdc", wintypes.HDC),
            ("fErase", wintypes.BOOL),
            ("rcPaint", wintypes.RECT),
            ("fRestore", wintypes.BOOL),
            ("fIncUpdate", wintypes.BOOL),
            ("rgbReserved", ctypes.c_byte * 32),
        ]

    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", wintypes.WPARAM),
            ("lParam", wintypes.LPARAM),
            ("time", wintypes.DWORD),
            ("pt", wintypes.POINT),
        ]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    _USER32 = ctypes.WinDLL("user32")
    _GDI32 = ctypes.WinDLL("gdi32")
    _KERNEL32 = ctypes.WinDLL("kernel32")

    # Configure signatures once at module import time to avoid multi-thread ctypes races.
    _USER32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _USER32.DefWindowProcW.restype = _LRESULT
    _USER32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _USER32.RegisterClassExW.restype = wintypes.ATOM
    _USER32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    _USER32.CreateWindowExW.restype = wintypes.HWND
    _USER32.DestroyWindow.argtypes = [wintypes.HWND]
    _USER32.DestroyWindow.restype = wintypes.BOOL
    _USER32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _USER32.ShowWindow.restype = wintypes.BOOL
    _USER32.SetLayeredWindowAttributes.argtypes = [
        wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD
    ]
    _USER32.SetLayeredWindowAttributes.restype = wintypes.BOOL
    _USER32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    _USER32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    _USER32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _USER32.GetWindowDisplayAffinity.restype = wintypes.BOOL
    _USER32.InvalidateRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT), wintypes.BOOL]
    _USER32.InvalidateRect.restype = wintypes.BOOL
    _USER32.BeginPaint.argtypes = [wintypes.HWND, ctypes.POINTER(_PAINTSTRUCT)]
    _USER32.BeginPaint.restype = wintypes.HDC
    _USER32.EndPaint.argtypes = [wintypes.HWND, ctypes.POINTER(_PAINTSTRUCT)]
    _USER32.EndPaint.restype = wintypes.BOOL
    _USER32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH]
    _USER32.FillRect.restype = ctypes.c_int
    _USER32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _USER32.GetClientRect.restype = wintypes.BOOL
    _USER32.AdjustWindowRectEx.argtypes = [
        ctypes.POINTER(wintypes.RECT), wintypes.DWORD, wintypes.BOOL, wintypes.DWORD
    ]
    _USER32.AdjustWindowRectEx.restype = wintypes.BOOL
    _USER32.SetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
    _USER32.SetWindowTextW.restype = wintypes.BOOL
    _USER32.PeekMessageW.argtypes = [
        ctypes.POINTER(_MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT
    ]
    _USER32.PeekMessageW.restype = wintypes.BOOL
    _USER32.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
    _USER32.TranslateMessage.restype = wintypes.BOOL
    _USER32.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
    _USER32.DispatchMessageW.restype = _LRESULT
    _USER32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _USER32.GetSystemMetrics.restype = ctypes.c_int
    _USER32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _USER32.PostMessageW.restype = wintypes.BOOL
    _USER32.PostQuitMessage.argtypes = [ctypes.c_int]
    _USER32.PostQuitMessage.restype = None

    _KERNEL32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _KERNEL32.GetModuleHandleW.restype = wintypes.HMODULE

    _GDI32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
    _GDI32.CreateSolidBrush.restype = wintypes.HBRUSH
    _GDI32.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.COLORREF]
    _GDI32.CreatePen.restype = wintypes.HPEN
    _GDI32.GetStockObject.argtypes = [ctypes.c_int]
    _GDI32.GetStockObject.restype = wintypes.HGDIOBJ
    _GDI32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _GDI32.SelectObject.restype = wintypes.HGDIOBJ
    _GDI32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _GDI32.DeleteObject.restype = wintypes.BOOL
    _GDI32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _GDI32.CreateCompatibleDC.restype = wintypes.HDC
    _GDI32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _GDI32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    _GDI32.DeleteDC.argtypes = [wintypes.HDC]
    _GDI32.DeleteDC.restype = wintypes.BOOL
    _GDI32.BitBlt.argtypes = [
        wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
    ]
    _GDI32.BitBlt.restype = wintypes.BOOL
    _GDI32.SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
    _GDI32.SetStretchBltMode.restype = ctypes.c_int
    _GDI32.StretchDIBits.argtypes = [
        wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.POINTER(_BITMAPINFO), wintypes.UINT, wintypes.DWORD,
    ]
    _GDI32.StretchDIBits.restype = ctypes.c_int
    _GDI32.Rectangle.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _GDI32.Rectangle.restype = wintypes.BOOL
    _GDI32.Ellipse.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _GDI32.Ellipse.restype = wintypes.BOOL
    _GDI32.MoveToEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _GDI32.MoveToEx.restype = wintypes.BOOL
    _GDI32.LineTo.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _GDI32.LineTo.restype = wintypes.BOOL


def _gaps_signature(
    gaps: Sequence[CognitiveGapRegion],
) -> tuple[tuple[float, float, float, float, str], ...]:
    return tuple(
        (
            round(g.box_norm[0], 3),
            round(g.box_norm[1], 3),
            round(g.box_norm[2], 3),
            round(g.box_norm[3], 3),
            g.reason,
        )
        for g in gaps
    )


class DesktopVisionHUD:
    """Top-most click-through Win32 HUD overlay excluded from screen capture."""

    def __init__(
        self,
        plant: OculomotorPlant,
        *,
        fovea_size_px: int = 420,
        fps: int = 30,
    ) -> None:
        self._plant = plant
        self._fovea_size_px = max(40, int(fovea_size_px))
        self._frame_interval_s = 1.0 / max(10, min(120, int(fps)))
        self._lock = threading.Lock()
        self._gaps: tuple[CognitiveGapRegion, ...] = ()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._hwnd: int = 0
        self._screen_w: int = 1920
        self._screen_h: int = 1080
        self.display_affinity: int = 0
        self.last_error: str | None = None
        self._frame_count: int = 0

    def update(self, gaps: Sequence[CognitiveGapRegion]) -> None:
        with self._lock:
            self._gaps = tuple(gaps)

    def snapshot(self) -> dict[str, Any]:
        pos, vel, saccading = self._plant.state_at(time.perf_counter() * 1000.0)
        with self._lock:
            gaps = list(self._gaps)
        return {
            "running": self._thread is not None and self._thread.is_alive(),
            "hwnd": self._hwnd,
            "display_affinity": self.display_affinity,
            "screen_size": [self._screen_w, self._screen_h],
            "gaze_xy": [round(pos[0], 4), round(pos[1], 4)],
            "gaze_vel": [round(vel[0], 4), round(vel[1], 4)],
            "is_saccading": saccading,
            "gap_count": len(gaps),
            "frames": self._frame_count,
            "last_error": self.last_error,
        }

    def start(self, *, timeout_s: float = 3.0) -> bool:
        if sys.platform != "win32":
            self.last_error = "DesktopVisionHUD requires Windows"
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._ready_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="msub-vision-hud", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=timeout_s)
        return self._hwnd != 0 and self.last_error is None

    def close(self, *, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._hwnd and sys.platform == "win32":
            try:
                _USER32.PostMessageW(ctypes.c_void_p(self._hwnd), 0x0010, 0, 0)  # WM_CLOSE
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
        self._hwnd = 0

    def _run_loop(self) -> None:
        try:
            COLOR_KEY = _rgb(1, 1, 1)
            CYAN = _rgb(56, 189, 248)     # #38BDF8
            AMBER = _rgb(245, 158, 11)    # #F59E0B
            NULL_BRUSH = 5
            PS_SOLID = 0
            PS_DASH = 1
            WM_DESTROY = 0x0002
            WM_PAINT = 0x000F
            WM_CLOSE = 0x0010
            PM_REMOVE = 0x0001
            WS_POPUP = 0x80000000
            WS_EX_TOPMOST = 0x00000008
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_LAYERED = 0x00080000
            WS_EX_NOACTIVATE = 0x08000000
            LWA_COLORKEY = 0x00000001
            SW_SHOWNOACTIVATE = 4

            bg_brush = _GDI32.CreateSolidBrush(COLOR_KEY)
            cyan_pen = _GDI32.CreatePen(PS_SOLID, 3, CYAN)
            cyan_thin = _GDI32.CreatePen(PS_SOLID, 2, CYAN)
            amber_pen = _GDI32.CreatePen(PS_DASH, 2, AMBER)
            null_brush = _GDI32.GetStockObject(NULL_BRUSH)

            self._screen_w = max(1, int(_USER32.GetSystemMetrics(0)))
            self._screen_h = max(1, int(_USER32.GetSystemMetrics(1)))
            sw, sh = self._screen_w, self._screen_h

            def _wndproc(hwnd, msg, wparam, lparam):
                if msg == WM_PAINT:
                    ps = _PAINTSTRUCT()
                    hdc = _USER32.BeginPaint(hwnd, ctypes.byref(ps))
                    try:
                        rc = wintypes.RECT(0, 0, sw, sh)
                        _USER32.FillRect(hdc, ctypes.byref(rc), bg_brush)
                        old_brush = _GDI32.SelectObject(hdc, null_brush)

                        # Draw amber cognitive-gap highlight boxes.
                        with self._lock:
                            gaps_now = self._gaps
                        if gaps_now:
                            old_pen = _GDI32.SelectObject(hdc, amber_pen)
                            for g in gaps_now:
                                x0 = int(round(g.box_norm[0] * sw))
                                y0 = int(round(g.box_norm[1] * sh))
                                x1 = int(round(g.box_norm[2] * sw))
                                y1 = int(round(g.box_norm[3] * sh))
                                _GDI32.Rectangle(hdc, x0, y0, x1, y1)
                            _GDI32.SelectObject(hdc, old_pen)

                        # Draw cyan smooth gaze reticle + 1:1 foveal box.
                        (gx, gy), _, _ = self._plant.state_at(time.perf_counter() * 1000.0)
                        cx = int(round(gx * sw))
                        cy = int(round(gy * sh))
                        half = self._fovea_size_px // 2
                        fx0 = max(0, min(sw - self._fovea_size_px, cx - half))
                        fy0 = max(0, min(sh - self._fovea_size_px, cy - half))
                        fx1 = fx0 + min(sw, self._fovea_size_px)
                        fy1 = fy0 + min(sh, self._fovea_size_px)

                        old_pen = _GDI32.SelectObject(hdc, cyan_thin)
                        _GDI32.Rectangle(hdc, fx0, fy0, fx1, fy1)
                        _GDI32.SelectObject(hdc, cyan_pen)
                        _GDI32.Ellipse(hdc, cx - 20, cy - 20, cx + 20, cy + 20)
                        _GDI32.MoveToEx(hdc, cx - 30, cy, None)
                        _GDI32.LineTo(hdc, cx + 30, cy)
                        _GDI32.MoveToEx(hdc, cx, cy - 30, None)
                        _GDI32.LineTo(hdc, cx, cy + 30)
                        _GDI32.SelectObject(hdc, old_pen)
                        _GDI32.SelectObject(hdc, old_brush)
                    finally:
                        _USER32.EndPaint(hwnd, ctypes.byref(ps))
                    self._frame_count += 1
                    return 0
                if msg == 0x0084:  # WM_NCHITTEST -> HTTRANSPARENT (-1)
                    return -1
                if msg == 0x0014:  # WM_ERASEBKGND
                    return 1
                if msg == WM_CLOSE:
                    _USER32.DestroyWindow(hwnd)
                    return 0
                if msg == WM_DESTROY:
                    _USER32.PostQuitMessage(0)
                    return 0
                return _USER32.DefWindowProcW(hwnd, msg, wparam, lparam)

            wndproc_cb = _WNDPROC(_wndproc)
            cls_name = f"MSubVisionHUD_{id(self)}"
            hinst = _KERNEL32.GetModuleHandleW(None)
            wc = _WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
            wc.lpfnWndProc = wndproc_cb
            wc.hInstance = hinst
            wc.lpszClassName = cls_name
            wc.hbrBackground = bg_brush
            if not _USER32.RegisterClassExW(ctypes.byref(wc)):
                self.last_error = "RegisterClassExW failed"
                self._ready_event.set()
                return

            ex_style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            hwnd = _USER32.CreateWindowExW(
                ex_style, cls_name, "MSub Vision HUD", WS_POPUP,
                0, 0, sw, sh, None, None, hinst, None,
            )
            if not hwnd:
                self.last_error = "CreateWindowExW failed"
                self._ready_event.set()
                return

            _USER32.SetLayeredWindowAttributes(hwnd, COLOR_KEY, 0, LWA_COLORKEY)
            if not _USER32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
                _USER32.SetWindowDisplayAffinity(hwnd, WDA_MONITOR)
            aff = wintypes.DWORD(0)
            _USER32.GetWindowDisplayAffinity(hwnd, ctypes.byref(aff))
            self.display_affinity = int(aff.value)

            _USER32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
            self._hwnd = int(hwnd)
            self._ready_event.set()

            msg = _MSG()
            last_painted_state: tuple[int, int, tuple[tuple[float, float, float, float, str], ...]] | None = None
            while not self._stop_event.is_set():
                while _USER32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                    if msg.message == 0x0012:  # WM_QUIT
                        self._stop_event.set()
                        break
                    _USER32.TranslateMessage(ctypes.byref(msg))
                    _USER32.DispatchMessageW(ctypes.byref(msg))
                if self._stop_event.is_set():
                    break
                (gx_now, gy_now), _, _ = self._plant.state_at(time.perf_counter() * 1000.0)
                with self._lock:
                    gaps_sig = _gaps_signature(self._gaps)
                cur_state = (int(round(gx_now * sw)), int(round(gy_now * sh)), gaps_sig)
                if cur_state != last_painted_state:
                    _USER32.InvalidateRect(hwnd, None, False)
                    last_painted_state = cur_state
                time.sleep(self._frame_interval_s)

            for obj in (bg_brush, cyan_pen, cyan_thin, amber_pen):
                _GDI32.DeleteObject(obj)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._ready_event.set()


class CameraMonitorHUD:
    """Resizable double-buffered Win32 popup monitor displaying camera feed + dual-color overlays."""

    def __init__(
        self,
        plant: OculomotorPlant,
        frame_source: Any,
        *,
        fovea_size_px: int = 420,
        window_size: tuple[int, int] = (800, 450),
        title: str | None = None,
        topmost: bool = False,
        fps: int = 30,
    ) -> None:
        self._plant = plant
        self._frame_source = frame_source
        self._fovea_size_px = max(40, int(fovea_size_px))
        self._window_size = (max(240, int(window_size[0])), max(160, int(window_size[1])))
        self._custom_title = str(title).strip() if title else None
        self._topmost = bool(topmost)
        self._frame_interval_s = 1.0 / max(10, min(120, int(fps)))
        self._lock = threading.Lock()
        self._gaps: tuple[CognitiveGapRegion, ...] = ()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._hwnd: int = 0
        self._client_w: int = self._window_size[0]
        self._client_h: int = self._window_size[1]
        self._frame_size: tuple[int, int] = (0, 0)
        self._last_frame_seq: int = 0
        self._frame_count: int = 0
        self.closed_by_user: bool = False
        self.last_error: str | None = None

    def _compose_title(self, frame_size: tuple[int, int]) -> str:
        if self._custom_title:
            return self._custom_title
        dev = str(getattr(self._frame_source, "device_name", "") or "").strip()
        fw, fh = frame_size
        base = "MSub 视觉监视器"
        if dev and fw > 0 and fh > 0:
            return f"{base} · {dev} ({fw}x{fh})"
        if dev:
            return f"{base} · {dev}"
        if fw > 0 and fh > 0:
            return f"{base} ({fw}x{fh})"
        return base

    def update(self, gaps: Sequence[CognitiveGapRegion]) -> None:
        with self._lock:
            self._gaps = tuple(gaps)

    def snapshot(self) -> dict[str, Any]:
        pos, vel, saccading = self._plant.state_at(time.perf_counter() * 1000.0)
        with self._lock:
            gaps = list(self._gaps)
        return {
            "running": self._thread is not None and self._thread.is_alive(),
            "closed_by_user": self.closed_by_user,
            "hwnd": self._hwnd,
            "window_size": [self._client_w, self._client_h],
            "frame_size": [self._frame_size[0], self._frame_size[1]],
            "frame_seq": self._last_frame_seq,
            "gaze_xy": [round(pos[0], 4), round(pos[1], 4)],
            "gaze_vel": [round(vel[0], 4), round(vel[1], 4)],
            "is_saccading": saccading,
            "gap_count": len(gaps),
            "frames": self._frame_count,
            "last_error": self.last_error,
        }

    def start(self, *, timeout_s: float = 3.0) -> bool:
        if sys.platform != "win32":
            self.last_error = "CameraMonitorHUD requires Windows"
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self.closed_by_user = False
        self.last_error = None
        self._stop_event.clear()
        self._ready_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="msub-camera-hud", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=timeout_s)
        return self._hwnd != 0 and self.last_error is None

    def close(self, *, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        hwnd = self._hwnd
        if hwnd and sys.platform == "win32":
            try:
                _USER32.PostMessageW(ctypes.c_void_p(hwnd), 0x0010, 0, 0)  # WM_CLOSE
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
        self._hwnd = 0

    def _run_loop(self) -> None:
        try:
            BG_COLOR = _rgb(11, 15, 23)     # #0B0F17
            CYAN = _rgb(56, 189, 248)       # #38BDF8
            AMBER = _rgb(245, 158, 11)      # #F59E0B
            NULL_BRUSH = 5
            PS_SOLID = 0
            PS_DASH = 1
            COLORONCOLOR = 3
            SRCCOPY = 0x00CC0020
            WM_DESTROY = 0x0002
            WM_SIZE = 0x0005
            WM_PAINT = 0x000F
            WM_ERASEBKGND = 0x0014
            WM_CLOSE = 0x0010
            PM_REMOVE = 0x0001
            WS_OVERLAPPEDWINDOW = 0x00CF0000
            WS_EX_TOPMOST = 0x00000008
            SW_SHOWNOACTIVATE = 4

            bg_brush = _GDI32.CreateSolidBrush(BG_COLOR)
            cyan_pen = _GDI32.CreatePen(PS_SOLID, 2, CYAN)
            cyan_thin = _GDI32.CreatePen(PS_SOLID, 1, CYAN)
            amber_pen = _GDI32.CreatePen(PS_DASH, 2, AMBER)
            null_brush = _GDI32.GetStockObject(NULL_BRUSH)

            def _paint_monitor(hdc: Any, cw: int, ch: int) -> None:
                mem_dc = _GDI32.CreateCompatibleDC(hdc)
                if not mem_dc:
                    return
                mem_bmp = _GDI32.CreateCompatibleBitmap(hdc, cw, ch)
                if not mem_bmp:
                    _GDI32.DeleteDC(mem_dc)
                    return
                old_bmp = _GDI32.SelectObject(mem_dc, mem_bmp)
                try:
                    rc_full = wintypes.RECT(0, 0, cw, ch)
                    _USER32.FillRect(mem_dc, ctypes.byref(rc_full), bg_brush)

                    snap = (
                        self._frame_source.latest_frame()
                        if hasattr(self._frame_source, "latest_frame")
                        else None
                    )
                    if snap is not None and snap.width > 0 and snap.height > 0:
                        fw, fh = int(snap.width), int(snap.height)
                        self._frame_size = (fw, fh)
                        self._last_frame_seq = int(snap.seq)
                        vx0, vy0, vw, vh = _fit_viewport(cw, ch, fw, fh)

                        bmi = _BITMAPINFO()
                        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
                        bmi.bmiHeader.biWidth = fw
                        bmi.bmiHeader.biHeight = -fh  # top-down DIB
                        bmi.bmiHeader.biPlanes = 1
                        bmi.bmiHeader.biBitCount = 32
                        bmi.bmiHeader.biCompression = 0  # BI_RGB
                        _GDI32.SetStretchBltMode(mem_dc, COLORONCOLOR)
                        _GDI32.StretchDIBits(
                            mem_dc,
                            vx0, vy0, vw, vh,
                            0, 0, fw, fh,
                            snap.bgra_bytes,
                            ctypes.byref(bmi),
                            0,
                            SRCCOPY,
                        )

                        old_brush = _GDI32.SelectObject(mem_dc, null_brush)
                        with self._lock:
                            gaps_now = self._gaps
                        if gaps_now:
                            old_pen = _GDI32.SelectObject(mem_dc, amber_pen)
                            for g in gaps_now:
                                x0 = vx0 + int(round(g.box_norm[0] * vw))
                                y0 = vy0 + int(round(g.box_norm[1] * vh))
                                x1 = vx0 + int(round(g.box_norm[2] * vw))
                                y1 = vy0 + int(round(g.box_norm[3] * vh))
                                _GDI32.Rectangle(mem_dc, x0, y0, x1, y1)
                            _GDI32.SelectObject(mem_dc, old_pen)

                        (gx, gy), _, _ = self._plant.state_at(time.perf_counter() * 1000.0)
                        if hasattr(self._frame_source, "effective_fovea_size"):
                            eff_fov = int(self._frame_source.effective_fovea_size(fw, fh))
                        else:
                            eff_fov = self._fovea_size_px
                        fx0_px, fy0_px, fx1_px, fy1_px = _clamp_fovea_box(fw, fh, (gx, gy), eff_fov)
                        rx0 = vx0 + int(round((fx0_px / fw) * vw))
                        ry0 = vy0 + int(round((fy0_px / fh) * vh))
                        rx1 = vx0 + int(round((fx1_px / fw) * vw))
                        ry1 = vy0 + int(round((fy1_px / fh) * vh))
                        cx = vx0 + int(round(gx * vw))
                        cy = vy0 + int(round(gy * vh))

                        old_pen = _GDI32.SelectObject(mem_dc, cyan_thin)
                        _GDI32.Rectangle(mem_dc, rx0, ry0, rx1, ry1)
                        _GDI32.SelectObject(mem_dc, cyan_pen)
                        _GDI32.Ellipse(mem_dc, cx - 14, cy - 14, cx + 14, cy + 14)
                        _GDI32.MoveToEx(mem_dc, cx - 22, cy, None)
                        _GDI32.LineTo(mem_dc, cx + 22, cy)
                        _GDI32.MoveToEx(mem_dc, cx, cy - 22, None)
                        _GDI32.LineTo(mem_dc, cx, cy + 22)
                        _GDI32.SelectObject(mem_dc, old_pen)
                        _GDI32.SelectObject(mem_dc, old_brush)

                    _GDI32.BitBlt(hdc, 0, 0, cw, ch, mem_dc, 0, 0, SRCCOPY)
                finally:
                    _GDI32.SelectObject(mem_dc, old_bmp)
                    _GDI32.DeleteObject(mem_bmp)
                    _GDI32.DeleteDC(mem_dc)

            def _wndproc(hwnd, msg, wparam, lparam):
                if msg == WM_PAINT:
                    ps = _PAINTSTRUCT()
                    hdc = _USER32.BeginPaint(hwnd, ctypes.byref(ps))
                    try:
                        rc = wintypes.RECT()
                        _USER32.GetClientRect(hwnd, ctypes.byref(rc))
                        cw = max(1, int(rc.right - rc.left))
                        ch = max(1, int(rc.bottom - rc.top))
                        self._client_w = cw
                        self._client_h = ch
                        _paint_monitor(hdc, cw, ch)
                    finally:
                        _USER32.EndPaint(hwnd, ctypes.byref(ps))
                    self._frame_count += 1
                    return 0
                if msg == WM_SIZE:
                    _USER32.InvalidateRect(hwnd, None, False)
                    return 0
                if msg == WM_ERASEBKGND:
                    return 1
                if msg == WM_CLOSE:
                    if not self._stop_event.is_set():
                        self.closed_by_user = True
                    _USER32.DestroyWindow(hwnd)
                    return 0
                if msg == WM_DESTROY:
                    self._hwnd = 0
                    _USER32.PostQuitMessage(0)
                    return 0
                return _USER32.DefWindowProcW(hwnd, msg, wparam, lparam)

            wndproc_cb = _WNDPROC(_wndproc)
            cls_name = f"MSubCameraMonitorHUD_{id(self)}"
            hinst = _KERNEL32.GetModuleHandleW(None)
            wc = _WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
            wc.lpfnWndProc = wndproc_cb
            wc.hInstance = hinst
            wc.lpszClassName = cls_name
            wc.hbrBackground = bg_brush
            if not _USER32.RegisterClassExW(ctypes.byref(wc)):
                self.last_error = "RegisterClassExW failed"
                self._ready_event.set()
                return

            ex_style = WS_EX_TOPMOST if self._topmost else 0
            adj = wintypes.RECT(0, 0, self._window_size[0], self._window_size[1])
            _USER32.AdjustWindowRectEx(ctypes.byref(adj), WS_OVERLAPPEDWINDOW, False, ex_style)
            win_w = max(240, int(adj.right - adj.left))
            win_h = max(160, int(adj.bottom - adj.top))
            init_title = self._compose_title(tuple(getattr(self._frame_source, "frame_size", (0, 0))))
            hwnd = _USER32.CreateWindowExW(
                ex_style, cls_name, init_title, WS_OVERLAPPEDWINDOW,
                120, 120, win_w, win_h, None, None, hinst, None,
            )
            if not hwnd:
                self.last_error = "CreateWindowExW failed"
                self._ready_event.set()
                return

            _USER32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
            self._hwnd = int(hwnd)
            _USER32.InvalidateRect(hwnd, None, False)
            self._ready_event.set()

            msg = _MSG()
            last_title = init_title
            last_state: tuple[int, int, int, int, int, tuple[tuple[float, float, float, float, str], ...]] | None = None
            while not self._stop_event.is_set() and self._hwnd:
                while _USER32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                    if msg.message == 0x0012:  # WM_QUIT
                        self._stop_event.set()
                        break
                    _USER32.TranslateMessage(ctypes.byref(msg))
                    _USER32.DispatchMessageW(ctypes.byref(msg))
                if self._stop_event.is_set() or not self._hwnd:
                    break

                snap = (
                    self._frame_source.latest_frame()
                    if hasattr(self._frame_source, "latest_frame")
                    else None
                )
                f_seq = int(snap.seq) if snap is not None else 0
                f_size = (int(snap.width), int(snap.height)) if snap is not None else (0, 0)
                new_title = self._compose_title(f_size)
                if new_title != last_title:
                    _USER32.SetWindowTextW(hwnd, new_title)
                    last_title = new_title

                (gx_now, gy_now), _, _ = self._plant.state_at(time.perf_counter() * 1000.0)
                with self._lock:
                    gaps_sig = _gaps_signature(self._gaps)
                cur_state = (
                    f_seq,
                    self._client_w,
                    self._client_h,
                    int(round(gx_now * max(1, self._client_w))),
                    int(round(gy_now * max(1, self._client_h))),
                    gaps_sig,
                )
                if cur_state != last_state:
                    _USER32.InvalidateRect(hwnd, None, False)
                    last_state = cur_state
                time.sleep(self._frame_interval_s)

            for obj in (bg_brush, cyan_pen, cyan_thin, amber_pen):
                _GDI32.DeleteObject(obj)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._ready_event.set()
