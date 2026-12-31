"""Win32 overlay window controller for MSub desktop chat.

Features (Windows only, pure stdlib ctypes):
- Top-right work-area placement aware of DPI scaling
- Always-on-top (HWND_TOPMOST) toggle
- Adjustable opacity via WS_EX_LAYERED + LWA_ALPHA (0.25 .. 1.0)
- Partial mouse click-through (WS_EX_TRANSPARENT) that dynamically disables
  passthrough when the cursor enters interactive zones (e.g. the bottom input
  dock) or while Alt is held down
- Smooth native-rate dragging and 8-edge resizing for frameless windows
- One-click collapse / expand keeping the top-right anchor intact
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import sys
import threading
import time
from typing import Any

_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_LAYERED = 0x00080000
_WS_EX_TOPMOST = 0x00000008
_LWA_ALPHA = 0x00000002

_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_SHOWWINDOW = 0x0040
_SW_MINIMIZE = 6
_WM_CLOSE = 0x0010
_SPI_GETWORKAREA = 0x0030
_VK_LBUTTON = 0x01
_VK_MENU = 0x12
_DWMWA_WINDOW_CORNER_PREFERENCE = 33
_DWMWCP_ROUND = 2

_VALID_EDGES = frozenset({"n", "s", "e", "w", "nw", "ne", "sw", "se"})
_DEFAULT_ZONES: tuple[tuple[float, float, float, float], ...] = ((0.0, 0.84, 1.0, 1.0),)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def point_in_normalized_zones(
    px: int,
    py: int,
    client_origin: tuple[int, int],
    client_size: tuple[int, int],
    zones: Sequence[tuple[float, float, float, float]],
    pad_px: int = 4,
) -> bool:
    """Return True if physical screen point (px, py) lies inside any normalized zone."""
    ox, oy = client_origin
    cw, ch = client_size
    if cw <= 0 or ch <= 0 or not zones:
        return False
    for z in zones:
        if len(z) != 4:
            continue
        x0, y0, x1, y1 = z
        if x1 <= x0 or y1 <= y0:
            continue
        left = ox + x0 * cw - pad_px
        top = oy + y0 * ch - pad_px
        right = ox + x1 * cw + pad_px
        bottom = oy + y1 * ch + pad_px
        if left <= px <= right and top <= py <= bottom:
            return True
    return False


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    _USER32 = ctypes.WinDLL("user32")
    _USER32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _USER32.GetWindowLongW.restype = wintypes.LONG
    _USER32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
    _USER32.SetWindowLongW.restype = wintypes.LONG
    _USER32.SetLayeredWindowAttributes.argtypes = [
        wintypes.HWND,
        wintypes.COLORREF,
        wintypes.BYTE,
        wintypes.DWORD,
    ]
    _USER32.SetLayeredWindowAttributes.restype = wintypes.BOOL
    _USER32.GetLayeredWindowAttributes.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.COLORREF),
        ctypes.POINTER(wintypes.BYTE),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _USER32.GetLayeredWindowAttributes.restype = wintypes.BOOL
    _USER32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    _USER32.SetWindowPos.restype = wintypes.BOOL
    _USER32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    _USER32.GetWindowRect.restype = wintypes.BOOL
    _USER32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    _USER32.GetClientRect.restype = wintypes.BOOL
    _USER32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(_POINT)]
    _USER32.ClientToScreen.restype = wintypes.BOOL
    _USER32.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
    _USER32.GetCursorPos.restype = wintypes.BOOL
    _USER32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _USER32.GetAsyncKeyState.restype = ctypes.c_short
    _USER32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _USER32.GetSystemMetrics.restype = ctypes.c_int
    _USER32.SystemParametersInfoW.argtypes = [
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        wintypes.UINT,
    ]
    _USER32.SystemParametersInfoW.restype = wintypes.BOOL
    _USER32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _USER32.ShowWindow.restype = wintypes.BOOL
    _USER32.PostMessageW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    _USER32.PostMessageW.restype = wintypes.BOOL
    _USER32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    _USER32.GetAncestor.restype = wintypes.HWND

    _GET_DPI_FOR_WINDOW = getattr(_USER32, "GetDpiForWindow", None)
    if _GET_DPI_FOR_WINDOW is not None:
        _GET_DPI_FOR_WINDOW.argtypes = [wintypes.HWND]
        _GET_DPI_FOR_WINDOW.restype = wintypes.UINT

    try:
        _DWMAPI = ctypes.WinDLL("dwmapi")
        _DWMAPI.DwmSetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        _DWMAPI.DwmSetWindowAttribute.restype = ctypes.c_long
    except OSError:
        _DWMAPI = None


def resolve_root_hwnd(widget_hwnd: int) -> int:
    """Resolve the top-level root HWND for a child widget handle on Windows."""
    if sys.platform != "win32" or not widget_hwnd:
        return int(widget_hwnd or 0)
    root = _USER32.GetAncestor(wintypes.HWND(int(widget_hwnd)), 2)  # GA_ROOT=2
    return int(root) if root else int(widget_hwnd)


class Win32OverlayController:
    """Thread-safe native overlay controller for transparency, topmost, passthrough, and drag."""

    def __init__(
        self,
        *,
        opacity: float = 0.82,
        always_on_top: bool = True,
        passthrough: bool = False,
        logical_width: int = 360,
        logical_height: int = 500,
        margin_right: int = 16,
        margin_top: int = 36,
    ) -> None:
        self._lock = threading.Lock()
        self._hwnd: int = 0
        self._close_callback: Callable[[], None] | None = None
        self._opacity: float = _clamp(opacity, 0.25, 1.0)
        self._always_on_top: bool = bool(always_on_top)
        self._passthrough: bool = bool(passthrough)
        self._is_transparent: bool = False
        self._dragging: bool = False
        self._collapsed: bool = False
        self._expanded_phys_h: int = 0
        self._logical_width: int = max(260, int(logical_width))
        self._logical_height: int = max(120, int(logical_height))
        self._margin_right: int = max(0, int(margin_right))
        self._margin_top: int = max(0, int(margin_top))
        self._zones: tuple[tuple[float, float, float, float], ...] = _DEFAULT_ZONES
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _window_scale(self, hwnd: int) -> float:
        if sys.platform != "win32" or not hwnd:
            return 1.0
        try:
            if _GET_DPI_FOR_WINDOW is not None:
                dpi = int(_GET_DPI_FOR_WINDOW(wintypes.HWND(hwnd)))
                if dpi >= 48:
                    return dpi / 96.0
        except Exception:
            pass
        return 1.0

    def _apply_alpha(self, hwnd: int, opacity: float) -> None:
        if sys.platform != "win32" or not hwnd:
            return
        h = wintypes.HWND(hwnd)
        ex = int(_USER32.GetWindowLongW(h, _GWL_EXSTYLE))
        if not (ex & _WS_EX_LAYERED):
            _USER32.SetWindowLongW(h, _GWL_EXSTYLE, ex | _WS_EX_LAYERED)
        alpha_byte = max(64, min(255, int(round(opacity * 255.0))))
        _USER32.SetLayeredWindowAttributes(h, 0, alpha_byte, _LWA_ALPHA)

    def _apply_transparent_style(self, hwnd: int, want_transparent: bool) -> None:
        if sys.platform != "win32" or not hwnd:
            self._is_transparent = bool(want_transparent)
            return
        h = wintypes.HWND(hwnd)
        ex = int(_USER32.GetWindowLongW(h, _GWL_EXSTYLE))
        has_tr = bool(ex & _WS_EX_TRANSPARENT)
        if want_transparent and not has_tr:
            _USER32.SetWindowLongW(h, _GWL_EXSTYLE, ex | _WS_EX_LAYERED | _WS_EX_TRANSPARENT)
        elif not want_transparent and has_tr:
            _USER32.SetWindowLongW(h, _GWL_EXSTYLE, ex & ~_WS_EX_TRANSPARENT)
        self._is_transparent = bool(want_transparent)

    def attach(
        self,
        hwnd: int,
        *,
        close_callback: Callable[[], None] | None = None,
        position_top_right: bool = True,
    ) -> None:
        clean_hwnd = int(hwnd or 0)
        with self._lock:
            self._hwnd = clean_hwnd
            self._close_callback = close_callback
            opacity = self._opacity
            topmost = self._always_on_top
            passthrough = self._passthrough

        if sys.platform != "win32" or not clean_hwnd:
            return

        h = wintypes.HWND(clean_hwnd)
        scale = self._window_scale(clean_hwnd)

        # Best-effort Win11 rounded corners for frameless overlay.
        if _DWMAPI is not None:
            try:
                pref = ctypes.c_int(_DWMWCP_ROUND)
                _DWMAPI.DwmSetWindowAttribute(
                    h,
                    _DWMWA_WINDOW_CORNER_PREFERENCE,
                    ctypes.byref(pref),
                    ctypes.sizeof(pref),
                )
            except Exception:
                pass

        self._apply_alpha(clean_hwnd, opacity)

        if position_top_right:
            wa = _RECT()
            ok_wa = bool(_USER32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(wa), 0))
            if not ok_wa or wa.right <= wa.left or wa.bottom <= wa.top:
                wa.left = 0
                wa.top = 0
                wa.right = int(_USER32.GetSystemMetrics(0))
                wa.bottom = int(_USER32.GetSystemMetrics(1))
            phys_w = int(round(self._logical_width * scale))
            phys_h = int(round(self._logical_height * scale))
            max_w = max(260, wa.right - wa.left - 16)
            max_h = max(120, wa.bottom - wa.top - 16)
            phys_w = min(phys_w, max_w)
            phys_h = min(phys_h, max_h)
            phys_x = max(wa.left + 8, wa.right - phys_w - int(round(self._margin_right * scale)))
            phys_y = max(wa.top + 8, wa.top + int(round(self._margin_top * scale)))
            self._expanded_phys_h = phys_h
            _USER32.SetWindowPos(
                h,
                wintypes.HWND(_HWND_TOPMOST if topmost else _HWND_NOTOPMOST),
                phys_x,
                phys_y,
                phys_w,
                phys_h,
                _SWP_SHOWWINDOW,
            )
        else:
            rc = _RECT()
            if _USER32.GetWindowRect(h, ctypes.byref(rc)):
                self._expanded_phys_h = max(120, rc.bottom - rc.top)
            _USER32.SetWindowPos(
                h,
                wintypes.HWND(_HWND_TOPMOST if topmost else _HWND_NOTOPMOST),
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE,
            )

        if passthrough:
            self.evaluate_cursor_once()
        else:
            self._apply_transparent_style(clean_hwnd, False)

        self._stop_event.clear()
        self._wake_event.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._hit_test_loop,
                name="msub-chat-overlay",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        th = self._thread
        if th is not None:
            th.join(timeout=1.5)
            self._thread = None
        with self._lock:
            self._hwnd = 0
            self._close_callback = None

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "supported": sys.platform == "win32",
                "attached": self._hwnd != 0,
                "opacity": round(self._opacity, 3),
                "always_on_top": self._always_on_top,
                "passthrough": self._passthrough,
                "collapsed": self._collapsed,
            }

    def set_opacity(self, opacity: float) -> dict[str, Any]:
        try:
            val = _clamp(float(opacity), 0.25, 1.0)
        except (TypeError, ValueError):
            val = self._opacity
        with self._lock:
            self._opacity = val
            hwnd = self._hwnd
        if hwnd:
            self._apply_alpha(hwnd, val)
        return self.state()

    def set_always_on_top(self, enabled: bool) -> dict[str, Any]:
        flag = bool(enabled)
        with self._lock:
            self._always_on_top = flag
            hwnd = self._hwnd
        if sys.platform == "win32" and hwnd:
            _USER32.SetWindowPos(
                wintypes.HWND(hwnd),
                wintypes.HWND(_HWND_TOPMOST if flag else _HWND_NOTOPMOST),
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE,
            )
        return self.state()

    def set_passthrough(self, enabled: bool) -> dict[str, Any]:
        flag = bool(enabled)
        with self._lock:
            self._passthrough = flag
            hwnd = self._hwnd
        if not flag:
            self._apply_transparent_style(hwnd, False)
        elif hwnd:
            self.evaluate_cursor_once()
        self._wake_event.set()
        return self.state()

    def set_interactive_zones(self, zones: Sequence[Sequence[float]]) -> dict[str, Any]:
        cleaned: list[tuple[float, float, float, float]] = []
        for raw in zones or ():
            if not isinstance(raw, (list, tuple)) or len(raw) != 4:
                continue
            try:
                x0 = _clamp(float(raw[0]), 0.0, 1.0)
                y0 = _clamp(float(raw[1]), 0.0, 1.0)
                x1 = _clamp(float(raw[2]), 0.0, 1.0)
                y1 = _clamp(float(raw[3]), 0.0, 1.0)
            except (TypeError, ValueError):
                continue
            if x1 > x0 and y1 > y0:
                cleaned.append((x0, y0, x1, y1))
        with self._lock:
            self._zones = tuple(cleaned) if cleaned else _DEFAULT_ZONES
        self._wake_event.set()
        return {"ok": True, "count": len(self._zones)}

    def evaluate_cursor_once(
        self,
        cursor_xy: tuple[int, int] | None = None,
        *,
        alt_pressed: bool | None = None,
    ) -> bool:
        """Evaluate whether WS_EX_TRANSPARENT should be active right now."""
        with self._lock:
            hwnd = self._hwnd
            passthrough = self._passthrough
            dragging = self._dragging
            zones = self._zones

        if not hwnd or not passthrough or dragging:
            self._apply_transparent_style(hwnd, False)
            return False

        if sys.platform != "win32":
            self._is_transparent = True
            return True

        is_alt = bool(_USER32.GetAsyncKeyState(_VK_MENU) & 0x8000) if alt_pressed is None else bool(alt_pressed)
        if is_alt:
            self._apply_transparent_style(hwnd, False)
            return False

        if cursor_xy is None:
            pt = _POINT()
            if not _USER32.GetCursorPos(ctypes.byref(pt)):
                self._apply_transparent_style(hwnd, False)
                return False
            px, py = int(pt.x), int(pt.y)
        else:
            px, py = int(cursor_xy[0]), int(cursor_xy[1])

        h = wintypes.HWND(hwnd)
        cr = _RECT()
        origin = _POINT(0, 0)
        if not _USER32.GetClientRect(h, ctypes.byref(cr)) or not _USER32.ClientToScreen(h, ctypes.byref(origin)):
            self._apply_transparent_style(hwnd, False)
            return False

        cw = cr.right - cr.left
        ch = cr.bottom - cr.top
        over_interactive = point_in_normalized_zones(
            px,
            py,
            (int(origin.x), int(origin.y)),
            (int(cw), int(ch)),
            zones,
            pad_px=4,
        )
        want_transparent = not over_interactive
        self._apply_transparent_style(hwnd, want_transparent)
        return want_transparent

    def _hit_test_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                passthrough = self._passthrough
                hwnd = self._hwnd
            if not passthrough or not hwnd:
                self._wake_event.wait(timeout=0.12)
                self._wake_event.clear()
                continue
            try:
                self.evaluate_cursor_once()
            except Exception:
                pass
            self._stop_event.wait(timeout=0.025)

    def set_collapsed(self, collapsed: bool, collapsed_logical_height: int = 92) -> dict[str, Any]:
        want = bool(collapsed)
        with self._lock:
            hwnd = self._hwnd
            prev = self._collapsed
            self._collapsed = want
        if sys.platform == "win32" and hwnd:
            h = wintypes.HWND(hwnd)
            rc = _RECT()
            if _USER32.GetWindowRect(h, ctypes.byref(rc)):
                scale = self._window_scale(hwnd)
                cur_w = max(200, rc.right - rc.left)
                cur_h = max(60, rc.bottom - rc.top)
                if want:
                    if not prev:
                        self._expanded_phys_h = cur_h
                    target_h = max(72, int(round(max(72, int(collapsed_logical_height)) * scale)))
                else:
                    target_h = (
                        self._expanded_phys_h
                        if self._expanded_phys_h > 120
                        else int(round(self._logical_height * scale))
                    )
                _USER32.SetWindowPos(
                    h,
                    wintypes.HWND(0),
                    rc.left,
                    rc.top,
                    cur_w,
                    target_h,
                    _SWP_NOZORDER | _SWP_NOACTIVATE,
                )
        return self.state()

    def start_drag(self) -> dict[str, Any]:
        with self._lock:
            hwnd = self._hwnd
            if not hwnd or sys.platform != "win32" or self._dragging:
                return {"ok": False}
            self._dragging = True
        self._apply_transparent_style(hwnd, False)

        def _drag_loop() -> None:
            try:
                h = wintypes.HWND(hwnd)
                pt0 = _POINT()
                rc0 = _RECT()
                if not _USER32.GetCursorPos(ctypes.byref(pt0)) or not _USER32.GetWindowRect(h, ctypes.byref(rc0)):
                    return
                x0, y0 = int(rc0.left), int(rc0.top)
                w0, h0 = int(rc0.right - rc0.left), int(rc0.bottom - rc0.top)
                start_t = time.monotonic()
                saw_down = bool(_USER32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
                while not self._stop_event.is_set():
                    is_down = bool(_USER32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
                    if is_down:
                        saw_down = True
                    elif saw_down or (time.monotonic() - start_t) > 0.05:
                        break
                    pt = _POINT()
                    if _USER32.GetCursorPos(ctypes.byref(pt)):
                        nx = x0 + (int(pt.x) - int(pt0.x))
                        ny = y0 + (int(pt.y) - int(pt0.y))
                        _USER32.SetWindowPos(
                            h,
                            wintypes.HWND(0),
                            nx,
                            ny,
                            w0,
                            h0,
                            _SWP_NOZORDER | _SWP_NOACTIVATE | _SWP_NOSIZE,
                        )
                    time.sleep(0.007)
            finally:
                with self._lock:
                    self._dragging = False
                self._wake_event.set()

        threading.Thread(target=_drag_loop, name="msub-chat-drag", daemon=True).start()
        return {"ok": True}

    def start_resize(self, edge: str) -> dict[str, Any]:
        clean_edge = str(edge or "").strip().lower()
        if clean_edge not in _VALID_EDGES:
            return {"ok": False}
        with self._lock:
            hwnd = self._hwnd
            if not hwnd or sys.platform != "win32" or self._dragging or self._collapsed:
                return {"ok": False}
            self._dragging = True
        self._apply_transparent_style(hwnd, False)

        def _resize_loop() -> None:
            try:
                h = wintypes.HWND(hwnd)
                pt0 = _POINT()
                rc0 = _RECT()
                if not _USER32.GetCursorPos(ctypes.byref(pt0)) or not _USER32.GetWindowRect(h, ctypes.byref(rc0)):
                    return
                scale = self._window_scale(hwnd)
                min_w = int(round(260 * scale))
                min_h = int(round(180 * scale))
                l0, t0, r0, b0 = int(rc0.left), int(rc0.top), int(rc0.right), int(rc0.bottom)
                start_t = time.monotonic()
                saw_down = bool(_USER32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
                while not self._stop_event.is_set():
                    is_down = bool(_USER32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
                    if is_down:
                        saw_down = True
                    elif saw_down or (time.monotonic() - start_t) > 0.05:
                        break
                    pt = _POINT()
                    if _USER32.GetCursorPos(ctypes.byref(pt)):
                        dx = int(pt.x) - int(pt0.x)
                        dy = int(pt.y) - int(pt0.y)
                        nl, nt, nr, nb = l0, t0, r0, b0
                        if "w" in clean_edge:
                            nl = min(r0 - min_w, l0 + dx)
                        if "e" in clean_edge:
                            nr = max(l0 + min_w, r0 + dx)
                        if "n" in clean_edge:
                            nt = min(b0 - min_h, t0 + dy)
                        if "s" in clean_edge:
                            nb = max(t0 + min_h, b0 + dy)
                        self._expanded_phys_h = nb - nt
                        _USER32.SetWindowPos(
                            h,
                            wintypes.HWND(0),
                            nl,
                            nt,
                            nr - nl,
                            nb - nt,
                            _SWP_NOZORDER | _SWP_NOACTIVATE,
                        )
                    time.sleep(0.007)
            finally:
                with self._lock:
                    self._dragging = False
                self._wake_event.set()

        threading.Thread(target=_resize_loop, name="msub-chat-resize", daemon=True).start()
        return {"ok": True}

    def minimize_window(self) -> dict[str, Any]:
        with self._lock:
            hwnd = self._hwnd
        if sys.platform == "win32" and hwnd:
            _USER32.ShowWindow(wintypes.HWND(hwnd), _SW_MINIMIZE)
            return {"ok": True}
        return {"ok": False}

    def close_window(self) -> dict[str, Any]:
        with self._lock:
            hwnd = self._hwnd
            cb = self._close_callback
        if cb is not None:
            threading.Timer(0.02, cb).start()
            return {"ok": True}
        if sys.platform == "win32" and hwnd:
            _USER32.PostMessageW(wintypes.HWND(hwnd), _WM_CLOSE, 0, 0)
            return {"ok": True}
        return {"ok": False}
