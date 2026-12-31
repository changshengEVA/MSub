"""Edition D ('侧缘微光 HUD') native Win32 per-pixel feathered desktop chat overlay.

Architecture (Windows only, 100% Python stdlib):
- Message stream (`HWND_STREAM`): WS_POPUP layered window rendered via built-in
  `gdiplus.dll` (PixelFormat32bppPARGB) + `UpdateLayeredWindow(ULW_ALPHA)`.
  Empty regions and left edge have true alpha=0 (zero box, zero border, zero
  white titlebar). Each right-aligned message floats over a smooth leftward-
  fading dark mist with a glowing right-edge 2.5px accent bar and text halo.
- Input capsule (`HWND_DOCK`): borderless `tk.Tk` (`overrideredirect(True)`,
  transparent color key) drawn as a sleek rounded stadium pill with a real
  borderless `tk.Entry` for rock-solid native Chinese IME input, drag grip,
  one-click `穿透` toggle, `◐` custom canvas micro-drawer, and `▾/▴` collapse.
- Click-through: when `穿透` is ON, `HWND_STREAM` sets `WS_EX_TRANSPARENT`
  (zero-polling native OS passthrough to underlying windows); holding `Alt`
  temporarily clears it so the mouse wheel can scroll message history.
"""
from __future__ import annotations

from collections.abc import Callable
import sys
import time
from typing import Any

from msub.chat.bridge import DesktopChatBridge

_COLOR_KEY = "#010203"
_PILL_BG = "#0D1526"
_PILL_BG_HOVER = "#16233D"
_PILL_BORDER = "#223454"
_PILL_BORDER_ACTIVE = "#38BDF8"
_FG_MAIN = "#F8FAFC"
_FG_MUTED = "#8FA0B8"
_FG_CYAN = "#7DD3FC"
_FG_RED = "#FDA4AF"
_DOT_LLM = "#34D399"
_DOT_TPL = "#94A3B8"

_GWL_STYLE = -16
_GWL_EXSTYLE = -20
_WS_POPUP = 0x80000000
_WS_CAPTION = 0x00C00000
_WS_THICKFRAME = 0x00040000
_WS_SYSMENU = 0x00080000
_WS_MINIMIZEBOX = 0x00020000
_WS_MAXIMIZEBOX = 0x00010000
_WS_EX_LAYERED = 0x00080000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_WS_EX_TRANSPARENT = 0x00000020
_SW_SHOWNOACTIVATE = 4
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020
_SWP_SHOWWINDOW = 0x0040
_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_SPI_GETWORKAREA = 0x0030
_ULW_ALPHA = 0x00000002
_AC_SRC_OVER = 0x00
_AC_SRC_ALPHA = 0x01
_VK_MENU = 0x12
_WM_LBUTTONDOWN = 0x0201
_WM_MOUSEWHEEL = 0x020A
_WM_SETCURSOR = 0x0020
_PIXEL_FORMAT_32BPP_PARGB = 0x000E200B
_UNIT_PIXEL = 2
_SMOOTHING_ANTIALIAS = 4
_TEXT_HINT_ANTIALIAS = 4
_WRAP_MODE_TILE_FLIP_X = 1
_STRING_ALIGN_FAR = 2
_STRING_ALIGN_NEAR = 0

_ROLE_ACCENT_RGB: dict[str, tuple[int, int, int]] = {
    "agent": (56, 189, 248),   # #38BDF8 cyan
    "user": (129, 140, 248),   # #818CF8 indigo
    "inner": (245, 158, 11),   # #F59E0B amber
    "error": (251, 113, 133),  # #FB7185 rose
}

_ROLE_TEXT_RGB: dict[str, tuple[int, int, int]] = {
    "agent": (248, 250, 252),  # #F8FAFC
    "user": (199, 210, 254),   # #C7D2FE
    "inner": (253, 230, 138),  # #FDE68A
    "error": (253, 164, 175),  # #FDA4AF
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _argb(a: int, r: int, g: int, b: int) -> int:
    return (
        ((max(0, min(255, int(a)))) << 24)
        | ((max(0, min(255, int(r)))) << 16)
        | ((max(0, min(255, int(g)))) << 8)
        | (max(0, min(255, int(b))))
    )


def _rounded_rect_points(x0: float, y0: float, x1: float, y1: float, r: float, steps: int = 6) -> list[float]:
    import math

    rad = max(0.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    pts: list[float] = []
    corners = (
        (x1 - rad, y0 + rad, -math.pi / 2.0, 0.0),
        (x1 - rad, y1 - rad, 0.0, math.pi / 2.0),
        (x0 + rad, y1 - rad, math.pi / 2.0, math.pi),
        (x0 + rad, y0 + rad, math.pi, 3.0 * math.pi / 2.0),
    )
    for cx, cy, a0, a1 in corners:
        for i in range(steps + 1):
            ang = a0 + (a1 - a0) * (i / steps)
            pts.extend((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    return pts


def _draw_round_rect(canvas: Any, x0: float, y0: float, x1: float, y1: float, r: float, **kw: Any) -> int:
    pts = _rounded_rect_points(x0, y0, x1, y1, r)
    return int(canvas.create_polygon(pts, smooth=False, **kw))


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _LRESULT = ctypes.c_ssize_t
    _WNDPROC = ctypes.WINFUNCTYPE(
        _LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    )

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    class _SIZE(ctypes.Structure):
        _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]

    class _BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", ctypes.c_ubyte),
            ("BlendFlags", ctypes.c_ubyte),
            ("SourceConstantAlpha", ctypes.c_ubyte),
            ("AlphaFormat", ctypes.c_ubyte),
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

    class _GdiplusStartupInput(ctypes.Structure):
        _fields_ = [
            ("GdiplusVersion", wintypes.UINT),
            ("DebugEventCallback", ctypes.c_void_p),
            ("SuppressBackgroundThread", wintypes.BOOL),
            ("SuppressExternalCodecs", wintypes.BOOL),
        ]

    class _PointF(ctypes.Structure):
        _fields_ = [("X", ctypes.c_float), ("Y", ctypes.c_float)]

    class _RectF(ctypes.Structure):
        _fields_ = [
            ("X", ctypes.c_float),
            ("Y", ctypes.c_float),
            ("Width", ctypes.c_float),
            ("Height", ctypes.c_float),
        ]

    _U32 = ctypes.WinDLL("user32")
    _G32 = ctypes.WinDLL("gdi32")
    _K32 = ctypes.WinDLL("kernel32")
    _GP = ctypes.WinDLL("gdiplus")

    _K32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _K32.GetModuleHandleW.restype = wintypes.HMODULE

    _U32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _U32.DefWindowProcW.restype = _LRESULT
    _U32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _U32.RegisterClassExW.restype = wintypes.ATOM
    _U32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    _U32.UnregisterClassW.restype = wintypes.BOOL
    _U32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    _U32.CreateWindowExW.restype = wintypes.HWND
    _U32.DestroyWindow.argtypes = [wintypes.HWND]
    _U32.DestroyWindow.restype = wintypes.BOOL
    _U32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _U32.ShowWindow.restype = wintypes.BOOL
    _U32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
    ]
    _U32.SetWindowPos.restype = wintypes.BOOL
    _U32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _U32.GetWindowLongW.restype = wintypes.LONG
    _U32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
    _U32.SetWindowLongW.restype = wintypes.LONG
    _U32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _U32.SetForegroundWindow.restype = wintypes.BOOL
    _U32.GetDC.argtypes = [wintypes.HWND]
    _U32.GetDC.restype = wintypes.HDC
    _U32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _U32.ReleaseDC.restype = ctypes.c_int
    _U32.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
    _U32.SystemParametersInfoW.restype = wintypes.BOOL
    _U32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _U32.GetSystemMetrics.restype = ctypes.c_int
    _U32.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
    _U32.GetCursorPos.restype = wintypes.BOOL
    _U32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _U32.GetAsyncKeyState.restype = ctypes.c_short
    _U32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    _U32.GetAncestor.restype = wintypes.HWND
    _U32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    _U32.LoadCursorW.restype = wintypes.HANDLE
    _U32.SetCursor.argtypes = [wintypes.HANDLE]
    _U32.SetCursor.restype = wintypes.HANDLE
    _U32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND,
        wintypes.HDC,
        ctypes.POINTER(_POINT),
        ctypes.POINTER(_SIZE),
        wintypes.HDC,
        ctypes.POINTER(_POINT),
        wintypes.COLORREF,
        ctypes.POINTER(_BLENDFUNCTION),
        wintypes.DWORD,
    ]
    _U32.UpdateLayeredWindow.restype = wintypes.BOOL

    _GET_DPI_FOR_WINDOW = getattr(_U32, "GetDpiForWindow", None)
    if _GET_DPI_FOR_WINDOW is not None:
        _GET_DPI_FOR_WINDOW.argtypes = [wintypes.HWND]
        _GET_DPI_FOR_WINDOW.restype = wintypes.UINT

    _G32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _G32.CreateCompatibleDC.restype = wintypes.HDC
    _G32.DeleteDC.argtypes = [wintypes.HDC]
    _G32.DeleteDC.restype = wintypes.BOOL
    _G32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _G32.SelectObject.restype = wintypes.HGDIOBJ
    _G32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _G32.DeleteObject.restype = wintypes.BOOL
    _G32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    _G32.CreateDIBSection.restype = wintypes.HBITMAP

    _GP.GdiplusStartup.argtypes = [
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(_GdiplusStartupInput), ctypes.c_void_p
    ]
    _GP.GdiplusStartup.restype = ctypes.c_int
    _GP.GdiplusShutdown.argtypes = [ctypes.c_size_t]
    _GP.GdiplusShutdown.restype = None
    _GP.GdipCreateBitmapFromScan0.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    ]
    _GP.GdipCreateBitmapFromScan0.restype = ctypes.c_int
    _GP.GdipDisposeImage.argtypes = [ctypes.c_void_p]
    _GP.GdipDisposeImage.restype = ctypes.c_int
    _GP.GdipGetImageGraphicsContext.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    _GP.GdipGetImageGraphicsContext.restype = ctypes.c_int
    _GP.GdipDeleteGraphics.argtypes = [ctypes.c_void_p]
    _GP.GdipDeleteGraphics.restype = ctypes.c_int
    _GP.GdipGraphicsClear.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    _GP.GdipGraphicsClear.restype = ctypes.c_int
    _GP.GdipSetSmoothingMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _GP.GdipSetSmoothingMode.restype = ctypes.c_int
    _GP.GdipSetTextRenderingHint.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _GP.GdipSetTextRenderingHint.restype = ctypes.c_int
    _GP.GdipCreateLineBrush.argtypes = [
        ctypes.POINTER(_PointF),
        ctypes.POINTER(_PointF),
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _GP.GdipCreateLineBrush.restype = ctypes.c_int
    _GP.GdipCreateSolidFill.argtypes = [wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
    _GP.GdipCreateSolidFill.restype = ctypes.c_int
    _GP.GdipDeleteBrush.argtypes = [ctypes.c_void_p]
    _GP.GdipDeleteBrush.restype = ctypes.c_int
    _GP.GdipFillRectangle.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float
    ]
    _GP.GdipFillRectangle.restype = ctypes.c_int
    _GP.GdipCreateFontFamilyFromName.argtypes = [
        ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    ]
    _GP.GdipCreateFontFamilyFromName.restype = ctypes.c_int
    _GP.GdipDeleteFontFamily.argtypes = [ctypes.c_void_p]
    _GP.GdipDeleteFontFamily.restype = ctypes.c_int
    _GP.GdipCreateFont.argtypes = [
        ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
    ]
    _GP.GdipCreateFont.restype = ctypes.c_int
    _GP.GdipDeleteFont.argtypes = [ctypes.c_void_p]
    _GP.GdipDeleteFont.restype = ctypes.c_int
    _GP.GdipCreateStringFormat.argtypes = [ctypes.c_int, wintypes.WORD, ctypes.POINTER(ctypes.c_void_p)]
    _GP.GdipCreateStringFormat.restype = ctypes.c_int
    _GP.GdipSetStringFormatAlign.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _GP.GdipSetStringFormatAlign.restype = ctypes.c_int
    _GP.GdipDeleteStringFormat.argtypes = [ctypes.c_void_p]
    _GP.GdipDeleteStringFormat.restype = ctypes.c_int
    _GP.GdipMeasureString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(_RectF),
        ctypes.c_void_p,
        ctypes.POINTER(_RectF),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _GP.GdipMeasureString.restype = ctypes.c_int
    _GP.GdipDrawString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(_RectF),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _GP.GdipDrawString.restype = ctypes.c_int


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.WinDLL("user32").SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.WinDLL("user32").SetProcessDPIAware()
            except Exception:
                pass


def _get_work_area() -> tuple[int, int, int, int]:
    if sys.platform != "win32":
        return (0, 0, 1920, 1080)
    wa = _RECT()
    ok = bool(_U32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(wa), 0))
    if ok and wa.right > wa.left and wa.bottom > wa.top:
        return (int(wa.left), int(wa.top), int(wa.right), int(wa.bottom))
    return (0, 0, int(_U32.GetSystemMetrics(0)), int(_U32.GetSystemMetrics(1)))


def _get_window_scale(hwnd: int) -> float:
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


def _make_hwnd_frameless_focusable(hwnd: int) -> None:
    """Strip Win32 frame chrome while keeping native keyboard/IME focusability."""
    if sys.platform != "win32" or not hwnd:
        return
    h = wintypes.HWND(hwnd)
    st = int(_U32.GetWindowLongW(h, _GWL_STYLE))
    strip = _WS_CAPTION | _WS_THICKFRAME | _WS_SYSMENU | _WS_MINIMIZEBOX | _WS_MAXIMIZEBOX
    # Signed 32-bit WS_POPUP (-0x80000000) prevents ctypes LONG overflow on Windows.
    new_st = (st & ~strip) | (-0x80000000)
    _U32.SetWindowLongW(h, _GWL_STYLE, new_st)


class _GdiPlusStreamSurface:
    """Zero-frame WS_POPUP layered message stream rendered with GDI+ PARGB gradients."""

    _class_seq = 0

    def __init__(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        scale: float,
        *,
        on_wheel: Callable[[int], None] | None = None,
        on_drag_start: Callable[[], None] | None = None,
    ) -> None:
        self.x = int(x)
        self.y = int(y)
        self.w = max(120, int(w))
        self.h = max(32, int(h))
        self.scale = float(scale)
        self._on_wheel = on_wheel
        self._on_drag_start = on_drag_start
        self._always_on_top = True
        self._transparent = False
        self._token = ctypes.c_size_t()
        self._hinst = _K32.GetModuleHandleW(None)
        _GdiPlusStreamSurface._class_seq += 1
        self._cls_name = f"MSubEdgeWhisper_{id(self)}_{_GdiPlusStreamSurface._class_seq}"
        self.hwnd: int = 0
        self._last_bgra: bytes = b""
        self._dib_w = 0
        self._dib_h = 0
        self._hdc_mem: Any = None
        self._hbmp: Any = None
        self._old_obj: Any = None
        self._bits = ctypes.c_void_p()

        inp = _GdiplusStartupInput(1, None, False, False)
        if _GP.GdiplusStartup(ctypes.byref(self._token), ctypes.byref(inp), None) != 0:
            raise RuntimeError("GdiplusStartup failed")

        # Keep strong reference to WNDPROC so Python GC never frees the callback.
        self._wndproc_ref = _WNDPROC(self._wndproc)
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = self._hinst
        wc.hCursor = _U32.LoadCursorW(None, ctypes.c_void_p(32512))  # IDC_ARROW
        wc.lpszClassName = self._cls_name
        atom = _U32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            err = ctypes.get_last_error()
            if err not in (0, 1410):
                raise RuntimeError(f"RegisterClassExW failed ({err})")

        ex_style = _WS_EX_LAYERED | _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE
        hwnd = _U32.CreateWindowExW(
            ex_style,
            self._cls_name,
            "MSubStream",
            _WS_POPUP,
            self.x,
            self.y,
            self.w,
            self.h,
            None,
            None,
            self._hinst,
            None,
        )
        if not hwnd:
            raise RuntimeError("CreateWindowExW failed for stream surface")
        self.hwnd = int(hwnd)
        _U32.ShowWindow(wintypes.HWND(self.hwnd), _SW_SHOWNOACTIVATE)

        self._font_family = self._load_font_family()
        self._font_main = ctypes.c_void_p()
        self._font_inner = ctypes.c_void_p()
        _GP.GdipCreateFont(
            self._font_family, ctypes.c_float(13.0 * self.scale), 0, _UNIT_PIXEL, ctypes.byref(self._font_main)
        )
        _GP.GdipCreateFont(
            self._font_family, ctypes.c_float(11.5 * self.scale), 2, _UNIT_PIXEL, ctypes.byref(self._font_inner)
        )
        self._fmt_right = ctypes.c_void_p()
        _GP.GdipCreateStringFormat(0, 0, ctypes.byref(self._fmt_right))
        _GP.GdipSetStringFormatAlign(self._fmt_right, _STRING_ALIGN_FAR)

    def _load_font_family(self) -> ctypes.c_void_p:
        for name in ("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "Arial"):
            fam = ctypes.c_void_p()
            if _GP.GdipCreateFontFamilyFromName(name, None, ctypes.byref(fam)) == 0 and fam.value:
                return fam
        raise RuntimeError("Unable to load GDI+ font family")

    def _wndproc(self, hwnd: Any, msg: int, wparam: int, lparam: int) -> int:
        if msg == _WM_MOUSEWHEEL and self._on_wheel is not None:
            delta = ctypes.c_short((wparam >> 16) & 0xFFFF).value
            self._on_wheel(delta)
            return 0
        if msg == _WM_LBUTTONDOWN and self._on_drag_start is not None:
            self._on_drag_start()
            return 0
        if msg == _WM_SETCURSOR:
            cur = _U32.LoadCursorW(None, ctypes.c_void_p(32646))  # IDC_SIZEALL
            if cur:
                _U32.SetCursor(cur)
            return 1
        return int(_U32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _ensure_dib(self, w: int, h: int) -> None:
        if self._dib_w == w and self._dib_h == h and self._hdc_mem and self._bits.value:
            return
        self._release_dib()
        hdc_scr = _U32.GetDC(None)
        if not hdc_scr:
            raise RuntimeError("GetDC(NULL) failed")
        try:
            self._hdc_mem = _G32.CreateCompatibleDC(hdc_scr)
            if not self._hdc_mem:
                raise RuntimeError("CreateCompatibleDC failed")
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = w
            bmi.bmiHeader.biHeight = -h  # top-down 32bpp
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = 0
            self._bits = ctypes.c_void_p()
            self._hbmp = _G32.CreateDIBSection(
                self._hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(self._bits), None, 0
            )
            if not self._hbmp or not self._bits.value:
                raise RuntimeError("CreateDIBSection failed")
            self._old_obj = _G32.SelectObject(self._hdc_mem, self._hbmp)
            self._dib_w = w
            self._dib_h = h
        finally:
            _U32.ReleaseDC(None, hdc_scr)

    def _release_dib(self) -> None:
        if self._hdc_mem and self._old_obj:
            _G32.SelectObject(self._hdc_mem, self._old_obj)
            self._old_obj = None
        if self._hbmp:
            _G32.DeleteObject(self._hbmp)
            self._hbmp = None
        if self._hdc_mem:
            _G32.DeleteDC(self._hdc_mem)
            self._hdc_mem = None
        self._bits = ctypes.c_void_p()
        self._dib_w = 0
        self._dib_h = 0

    def set_geometry(self, x: int, y: int, w: int, h: int) -> None:
        self.x = int(x)
        self.y = int(y)
        self.w = max(120, int(w))
        self.h = max(32, int(h))
        if self.hwnd:
            _U32.SetWindowPos(
                wintypes.HWND(self.hwnd),
                wintypes.HWND(_HWND_TOPMOST if self._always_on_top else _HWND_NOTOPMOST),
                self.x,
                self.y,
                self.w,
                self.h,
                _SWP_NOACTIVATE,
            )

    def set_always_on_top(self, enabled: bool) -> None:
        self._always_on_top = bool(enabled)
        if self.hwnd:
            _U32.SetWindowPos(
                wintypes.HWND(self.hwnd),
                wintypes.HWND(_HWND_TOPMOST if self._always_on_top else _HWND_NOTOPMOST),
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE,
            )

    def set_passthrough(self, enabled: bool) -> None:
        want = bool(enabled)
        self._transparent = want
        if not self.hwnd:
            return
        h = wintypes.HWND(self.hwnd)
        ex = int(_U32.GetWindowLongW(h, _GWL_EXSTYLE))
        has_tr = bool(ex & _WS_EX_TRANSPARENT)
        if want and not has_tr:
            _U32.SetWindowLongW(h, _GWL_EXSTYLE, ex | _WS_EX_LAYERED | _WS_EX_TRANSPARENT)
        elif not want and has_tr:
            _U32.SetWindowLongW(h, _GWL_EXSTYLE, ex & ~_WS_EX_TRANSPARENT)

    def sample_alpha(self, x: int, y: int) -> int:
        if not self._last_bgra or self._dib_w <= 0 or self._dib_h <= 0:
            return 0
        cx = max(0, min(self._dib_w - 1, int(x)))
        cy = max(0, min(self._dib_h - 1, int(y)))
        return int(self._last_bgra[(cy * self._dib_w + cx) * 4 + 3])

    def render(
        self,
        items: list[dict[str, Any]],
        *,
        opacity: float,
        show_inner: bool,
        collapsed: bool,
        scroll_offset_px: float = 0.0,
    ) -> float:
        """Render Edition D feathered message lines and return clamped scroll_offset_px."""
        if not self.hwnd:
            return 0.0
        w, h, sc = self.w, self.h, self.scale
        self._ensure_dib(w, h)

        gp_bmp = ctypes.c_void_p()
        gfx = ctypes.c_void_p()
        if _GP.GdipCreateBitmapFromScan0(w, h, w * 4, _PIXEL_FORMAT_32BPP_PARGB, self._bits, ctypes.byref(gp_bmp)) != 0:
            return scroll_offset_px
        try:
            if _GP.GdipGetImageGraphicsContext(gp_bmp, ctypes.byref(gfx)) != 0:
                return scroll_offset_px
            _GP.GdipSetSmoothingMode(gfx, _SMOOTHING_ANTIALIAS)
            _GP.GdipSetTextRenderingHint(gfx, _TEXT_HINT_ANTIALIAS)
            _GP.GdipGraphicsClear(gfx, 0x00000000)

            visible: list[dict[str, Any]] = []
            for ev in items:
                role = str(ev.get("role") or "")
                if role == "inner" and not show_inner:
                    continue
                if role in ("user", "agent", "inner", "error"):
                    visible.append(ev)

            if collapsed:
                picked = [ev for ev in visible if ev.get("role") in ("agent", "user")]
                visible = picked[-1:] if picked else []

            pad_r = 12.0 * sc
            bar_w = 2.6 * sc
            bar_gap = 8.0 * sc
            text_x = 18.0 * sc
            text_w = max(80.0, w - text_x - pad_r - bar_w - bar_gap)
            gap_y = 6.5 * sc
            pad_v = 4.5 * sc
            shade_left_x = w * 0.08
            shade_right_x = w - 2.0 * sc

            measured: list[tuple[dict[str, Any], str, float]] = []
            total_h = 0.0
            for ev in reversed(visible):
                role = str(ev.get("role") or "agent")
                raw = " ".join(str(ev.get("text") or "").split())
                if not raw:
                    continue
                if role == "inner":
                    tag = str(ev.get("tag") or "").strip()
                    disp = f"◌ [{tag}] {raw}" if tag else f"◌ {raw}"
                else:
                    disp = raw
                if collapsed and len(disp) > 26:
                    disp = disp[:25] + "…"
                font = self._font_inner if role == "inner" else self._font_main
                layout = _RectF(text_x, 0.0, text_w, 600.0 * sc)
                bound = _RectF()
                _GP.GdipMeasureString(
                    gfx, disp, len(disp), font, ctypes.byref(layout), self._fmt_right, ctypes.byref(bound), None, None
                )
                bh = max(16.0 * sc, float(bound.Height))
                measured.append((ev, disp, bh))
                total_h += bh + pad_v * 2.0 + gap_y
                if not collapsed and len(measured) >= 40:
                    break

            max_scroll = max(0.0, total_h - h + 16.0 * sc) if not collapsed else 0.0
            eff_scroll = _clamp(scroll_offset_px, 0.0, max_scroll)
            y_cursor = h - 4.0 * sc + eff_scroll
            fade_zone = max(36.0 * sc, 72.0 * sc)

            for ev, disp, bh in measured:
                role = str(ev.get("role") or "agent")
                block_h = bh + pad_v * 2.0
                block_top = y_cursor - block_h
                block_bottom = y_cursor
                y_cursor = block_top - gap_y
                if block_top > h:
                    continue
                if block_bottom < 0:
                    break

                if collapsed:
                    v_fade = 1.0
                else:
                    v_fade = _clamp(block_bottom / fade_zone, 0.22, 1.0)
                eff_op = _clamp(opacity, 0.25, 1.0) * v_fade

                # 1) Smooth leftward-feathered dark mist behind this single message line (no outer box!)
                shade_a = int(round(178.0 * eff_op))
                p1 = _PointF(shade_left_x, block_top)
                p2 = _PointF(shade_right_x, block_top)
                mist_br = ctypes.c_void_p()
                if _GP.GdipCreateLineBrush(
                    ctypes.byref(p1),
                    ctypes.byref(p2),
                    _argb(0, 10, 14, 24),
                    _argb(shade_a, 10, 14, 24),
                    _WRAP_MODE_TILE_FLIP_X,
                    ctypes.byref(mist_br),
                ) == 0:
                    _GP.GdipFillRectangle(gfx, mist_br, shade_left_x, block_top, shade_right_x - shade_left_x, block_h)
                    _GP.GdipDeleteBrush(mist_br)

                # 2) Right-edge 2.5px glowing vertical accent bar
                ar, ag, ab = _ROLE_ACCENT_RGB.get(role, (56, 189, 248))
                bar_x = w - pad_r + 2.0 * sc
                glow_br = ctypes.c_void_p()
                if _GP.GdipCreateSolidFill(_argb(int(58 * eff_op), ar, ag, ab), ctypes.byref(glow_br)) == 0:
                    _GP.GdipFillRectangle(gfx, glow_br, bar_x - 2.5 * sc, block_top + 2.0 * sc, bar_w + 5.0 * sc, max(6.0, block_h - 4.0 * sc))
                    _GP.GdipDeleteBrush(glow_br)
                bar_br = ctypes.c_void_p()
                if _GP.GdipCreateSolidFill(_argb(int(245 * eff_op), ar, ag, ab), ctypes.byref(bar_br)) == 0:
                    _GP.GdipFillRectangle(gfx, bar_br, bar_x, block_top + 3.0 * sc, bar_w, max(6.0, block_h - 6.0 * sc))
                    _GP.GdipDeleteBrush(bar_br)

                # 3) Soft dark halo + crisp right-aligned text
                font = self._font_inner if role == "inner" else self._font_main
                tr, tg, tb = _ROLE_TEXT_RGB.get(role, (248, 250, 252))
                shadow_rect = _RectF(text_x + 1.1 * sc, block_top + pad_v + 1.1 * sc, text_w, bh + 4.0 * sc)
                txt_rect = _RectF(text_x, block_top + pad_v, text_w, bh + 4.0 * sc)
                sh_br = ctypes.c_void_p()
                if _GP.GdipCreateSolidFill(_argb(int(205 * eff_op), 0, 0, 0), ctypes.byref(sh_br)) == 0:
                    _GP.GdipDrawString(gfx, disp, len(disp), font, ctypes.byref(shadow_rect), self._fmt_right, sh_br)
                    _GP.GdipDeleteBrush(sh_br)
                tx_br = ctypes.c_void_p()
                if _GP.GdipCreateSolidFill(_argb(int(252 * eff_op), tr, tg, tb), ctypes.byref(tx_br)) == 0:
                    _GP.GdipDrawString(gfx, disp, len(disp), font, ctypes.byref(txt_rect), self._fmt_right, tx_br)
                    _GP.GdipDeleteBrush(tx_br)

            self._last_bgra = ctypes.string_at(self._bits.value, w * h * 4)

            hdc_scr = _U32.GetDC(None)
            try:
                dst = _POINT(self.x, self.y)
                sz = _SIZE(w, h)
                src = _POINT(0, 0)
                blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
                _U32.UpdateLayeredWindow(
                    wintypes.HWND(self.hwnd),
                    hdc_scr,
                    ctypes.byref(dst),
                    ctypes.byref(sz),
                    self._hdc_mem,
                    ctypes.byref(src),
                    0,
                    ctypes.byref(blend),
                    _ULW_ALPHA,
                )
            finally:
                _U32.ReleaseDC(None, hdc_scr)

            return eff_scroll
        finally:
            if gfx.value:
                _GP.GdipDeleteGraphics(gfx)
            if gp_bmp.value:
                _GP.GdipDisposeImage(gp_bmp)

    def destroy(self) -> None:
        if self.hwnd:
            _U32.DestroyWindow(wintypes.HWND(self.hwnd))
            self.hwnd = 0
        self._release_dib()
        if getattr(self, "_fmt_right", None) and self._fmt_right.value:
            _GP.GdipDeleteStringFormat(self._fmt_right)
            self._fmt_right = ctypes.c_void_p()
        if getattr(self, "_font_main", None) and self._font_main.value:
            _GP.GdipDeleteFont(self._font_main)
            self._font_main = ctypes.c_void_p()
        if getattr(self, "_font_inner", None) and self._font_inner.value:
            _GP.GdipDeleteFont(self._font_inner)
            self._font_inner = ctypes.c_void_p()
        if getattr(self, "_font_family", None) and self._font_family.value:
            _GP.GdipDeleteFontFamily(self._font_family)
            self._font_family = ctypes.c_void_p()
        try:
            _U32.UnregisterClassW(self._cls_name, self._hinst)
        except Exception:
            pass
        if self._token.value:
            _GP.GdiplusShutdown(self._token)
            self._token = ctypes.c_size_t()


class EdgeWhisperHUD:
    """Edition D ('侧缘微光 HUD') desktop chat controller using zero external deps."""

    def __init__(
        self,
        bridge: DesktopChatBridge,
        *,
        opacity: float = 0.82,
        always_on_top: bool = True,
        passthrough: bool = False,
        auto_close_ms: int | None = None,
        on_ready_probe: Callable[[EdgeWhisperHUD], None] | None = None,
    ) -> None:
        self.bridge = bridge
        self.opacity = _clamp(opacity, 0.25, 1.0)
        self.always_on_top = bool(always_on_top)
        self.passthrough = bool(passthrough)
        self.show_inner = False
        self.collapsed = False
        self._drawer_open = False
        self._profile_win: Any = None
        self._auto_close_ms = auto_close_ms
        self._on_ready_probe = on_ready_probe

        self._items: list[dict[str, Any]] = []
        self._session_id = ""
        self._last_seq = 0
        self._is_llm = False
        self._profile_name = ""
        self._profiles_enabled = False
        self._lab_url = ""
        self._scroll_px = 0.0
        self._dirty = True
        self._alt_temp_active = False
        self._reset_armed_until = 0.0
        self._drag_origin: tuple[int, int, int, int] | None = None
        self._alive = True

        self.root: Any = None
        self.drawer: Any = None
        self.stream: _GdiPlusStreamSurface | None = None
        self.hwnd_dock: int = 0
        self.hwnd_stream: int = 0

    def _layout_positions(self) -> tuple[int, int, int, int]:
        stream_h = int(round((40 if self.collapsed else 290) * self._scale))
        gap = int(round(4 * self._scale))
        sx = self._anchor_right - self._stream_w
        sy = self._anchor_top
        dx = self._anchor_right - self._dock_w
        dy = sy + stream_h + gap
        return sx, sy, dx, dy

    def _apply_geometry(self) -> None:
        sx, sy, dx, dy = self._layout_positions()
        stream_h = int(round((40 if self.collapsed else 290) * self._scale))
        if self.stream is not None:
            self.stream.set_geometry(sx, sy, self._stream_w, stream_h)
        if self.root is not None:
            if sys.platform == "win32" and self.hwnd_dock:
                _U32.SetWindowPos(
                    wintypes.HWND(self.hwnd_dock),
                    wintypes.HWND(_HWND_TOPMOST if self.always_on_top else _HWND_NOTOPMOST),
                    dx,
                    dy,
                    self._dock_w,
                    self._dock_h,
                    _SWP_FRAMECHANGED | _SWP_SHOWWINDOW,
                )
            else:
                self.root.geometry(f"{self._dock_w}x{self._dock_h}+{dx}+{dy}")
        if self.drawer is not None and self._drawer_open:
            dr_w = self._dock_w
            dr_h = self._drawer_h
            self.drawer.geometry(f"{dr_w}x{dr_h}+{dx}+{dy + self._dock_h + int(round(6 * self._scale))}")
        self._dirty = True

    def _redraw_dock(self) -> None:
        c = self._dock_canvas
        c.delete("all")
        w, h, sc = self._dock_w, self._dock_h, self._scale
        border_col = _PILL_BORDER_ACTIVE if (self._entry_focused or self.passthrough) else _PILL_BORDER
        _draw_round_rect(c, 1, 1, w - 1, h - 1, h / 2.0, fill=_PILL_BG, outline=border_col, width=max(1, int(round(1.5 * sc))))

        # Status dot
        dot_col = _DOT_LLM if self._is_llm else _DOT_TPL
        cx = int(round(28 * sc))
        cy = h // 2
        r = max(3, int(round(3.5 * sc)))
        c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=dot_col, outline="")

        # Drag grip
        c.create_text(int(round(14 * sc)), cy, text="⠿", fill=_FG_MUTED, font=("Segoe UI Symbol", 9))

        # Action micro-chips right side
        for key, x0, x1, label, is_active, is_close in self._dock_chips:
            y0, y1 = int(round(8 * sc)), h - int(round(8 * sc))
            hov = self._dock_hover == key
            if is_active:
                fill, fg, out = "#11324A", _FG_CYAN, "#38BDF8"
            elif hov and is_close:
                fill, fg, out = "#3F1722", _FG_RED, ""
            elif hov:
                fill, fg, out = _PILL_BG_HOVER, _FG_MAIN, ""
            else:
                fill, fg, out = "", _FG_MUTED, ""
            if fill:
                _draw_round_rect(c, x0, y0, x1, y1, (y1 - y0) / 2.0, fill=fill, outline=out, width=1 if out else 0)
            c.create_text((x0 + x1) / 2.0, cy, text=label, fill=fg, font=("Microsoft YaHei UI", 8))

    def _redraw_drawer(self) -> None:
        if self.drawer is None or not self._drawer_open:
            return
        c = self._dr_canvas
        c.delete("all")
        w, h, sc = self._dock_w, self._drawer_h, self._scale
        _draw_round_rect(c, 1, 1, w - 1, h - 1, 14 * sc, fill=_PILL_BG, outline=_PILL_BORDER, width=1)

        # Row 1: Opacity slider + Pin chip
        ry1 = int(round(20 * sc))
        c.create_text(int(round(24 * sc)), ry1, text="透明", fill=_FG_MUTED, font=("Microsoft YaHei UI", 8))
        sx0, sx1 = self._slider_bounds
        c.create_line(sx0, ry1, sx1, ry1, fill="#223454", width=max(2, int(round(3 * sc))), capstyle="round")
        frac = (self.opacity - 0.25) / 0.75
        kx = sx0 + (sx1 - sx0) * _clamp(frac, 0.0, 1.0)
        c.create_line(sx0, ry1, kx, ry1, fill="#38BDF8", width=max(2, int(round(3 * sc))), capstyle="round")
        kr = int(round(5.5 * sc))
        c.create_oval(kx - kr, ry1 - kr, kx + kr, ry1 + kr, fill="#7DD3FC", outline="#0D1526", width=1)
        c.create_text(sx1 + int(round(20 * sc)), ry1, text=f"{int(round(self.opacity * 100))}%", fill=_FG_MAIN, font=("Consolas", 8))

        # Pin button right of row 1
        px0, px1 = w - int(round(48 * sc)), w - int(round(12 * sc))
        py0, py1 = ry1 - int(round(10 * sc)), ry1 + int(round(10 * sc))
        p_fill = "#11324A" if self.always_on_top else _PILL_BG_HOVER
        p_fg = _FG_CYAN if self.always_on_top else _FG_MUTED
        _draw_round_rect(c, px0, py0, px1, py1, 8 * sc, fill=p_fill, outline="#38BDF8" if self.always_on_top else "", width=1)
        c.create_text((px0 + px1) / 2.0, ry1, text="置顶", fill=p_fg, font=("Microsoft YaHei UI", 8))

        # Row 2: tool chips
        ry2 = int(round(52 * sc))
        reset_armed = time.monotonic() < self._reset_armed_until
        chips = self._drawer_tool_chips(reset_armed)
        for key, x0, x1, label, active, danger in chips:
            y0, y1 = ry2 - int(round(11 * sc)), ry2 + int(round(11 * sc))
            if danger:
                fill, fg, out = "#3F1722", _FG_RED, "#FB7185"
            elif active:
                fill, fg, out = "#11324A", _FG_CYAN, "#38BDF8"
            else:
                fill, fg, out = _PILL_BG_HOVER, _FG_MAIN, ""
            _draw_round_rect(c, x0, y0, x1, y1, 8 * sc, fill=fill, outline=out, width=1 if out else 0)
            c.create_text((x0 + x1) / 2.0, ry2, text=label, fill=fg, font=("Microsoft YaHei UI", 8))

    def _drawer_tool_chips(self, reset_armed: bool) -> list[tuple[str, float, float, str, bool, bool]]:
        sc = self._scale
        x = 12 * sc
        out: list[tuple[str, float, float, str, bool, bool]] = []
        specs: list[tuple[str, float, str, bool, bool]] = [("inner", 42, "内心", self.show_inner, False)]
        if self._profiles_enabled:
            pname = self._profile_name or "main"
            disp = f"档:{pname[:6]}"
            specs.append(("env", 68, disp, False, False))
        specs.append(("clip", 42, "截取", False, False))
        if self._lab_url:
            specs.append(("lab", 48, "实验台", False, False))
        specs.append(("reset", 54 if reset_armed else 42, "确认?" if reset_armed else "清空", False, reset_armed))
        for key, lw, label, active, danger in specs:
            cw = lw * sc
            out.append((key, x, x + cw, label, active, danger))
            x += cw + 5 * sc
        return out

    def _build_dock_chips(self) -> None:
        w, sc = self._dock_w, self._scale
        right = w - 9 * sc
        fold_lbl = "▴" if self.collapsed else "▾"
        specs = [
            ("close", 20, "×", False, True),
            ("fold", 20, fold_lbl, self.collapsed, False),
            ("drawer", 20, "◐", self._drawer_open, False),
            ("pass", 34, "穿透", self.passthrough, False),
        ]
        chips: list[tuple[str, float, float, str, bool, bool]] = []
        for key, lw, label, active, is_close in specs:
            cw = lw * sc
            x1 = right
            x0 = x1 - cw
            chips.append((key, x0, x1, label, active, is_close))
            right = x0 - 2 * sc
        self._dock_chips = chips

    def _toggle_passthrough(self) -> None:
        self.passthrough = not self.passthrough
        if self.stream is not None:
            self.stream.set_passthrough(self.passthrough and not self._alt_temp_active)
        self._build_dock_chips()
        self._redraw_dock()

    def _toggle_collapsed(self) -> None:
        self.collapsed = not self.collapsed
        if self.collapsed and self._drawer_open:
            self._toggle_drawer(False)
        self._scroll_px = 0.0
        self._build_dock_chips()
        self._apply_geometry()
        self._redraw_dock()
        self.render_now()

    def _toggle_drawer(self, force: bool | None = None) -> None:
        want = (not self._drawer_open) if force is None else bool(force)
        self._drawer_open = want
        if self.drawer is not None:
            if want:
                self._apply_geometry()
                self.drawer.deiconify()
                self._redraw_drawer()
            else:
                self.drawer.withdraw()
                self._close_profile_popup()
        self._build_dock_chips()
        self._redraw_dock()

    def _set_opacity(self, val: float) -> None:
        self.opacity = _clamp(val, 0.25, 1.0)
        if self.root is not None:
            self.root.attributes("-alpha", max(0.35, self.opacity))
        if self.drawer is not None:
            self.drawer.attributes("-alpha", max(0.45, self.opacity))
        self._dirty = True
        self._redraw_drawer()

    def _toggle_topmost(self) -> None:
        self.always_on_top = not self.always_on_top
        if self.root is not None:
            self.root.attributes("-topmost", self.always_on_top)
            if sys.platform == "win32" and self.hwnd_dock:
                _U32.SetWindowPos(
                    wintypes.HWND(self.hwnd_dock),
                    wintypes.HWND(_HWND_TOPMOST if self.always_on_top else _HWND_NOTOPMOST),
                    0,
                    0,
                    0,
                    0,
                    _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE,
                )
        if self.drawer is not None:
            self.drawer.attributes("-topmost", self.always_on_top)
        if self.stream is not None:
            self.stream.set_always_on_top(self.always_on_top)
        self._redraw_drawer()

    def _activate_entry(self) -> None:
        if self.root is None or not hasattr(self, "_entry"):
            return
        if sys.platform == "win32" and self.hwnd_dock:
            try:
                _U32.SetForegroundWindow(wintypes.HWND(self.hwnd_dock))
            except Exception:
                pass
        try:
            self._entry.focus_force()
        except Exception:
            pass

    def _close_profile_popup(self) -> None:
        if self._profile_win is not None:
            try:
                self._profile_win.destroy()
            except Exception:
                pass
            self._profile_win = None

    def _open_profile_popup(self) -> None:
        import tkinter as tk

        self._close_profile_popup()
        res = self.bridge.list_profiles()
        if not res.get("ok"):
            return
        cur = str(res.get("current") or "")
        profs = list(res.get("profiles") or [])
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", self.always_on_top)
        win.configure(bg=_PILL_BORDER)
        inner = tk.Frame(win, bg=_PILL_BG, padx=8, pady=6)
        inner.pack(padx=1, pady=1, fill=tk.BOTH, expand=True)
        for p in profs:
            nm = str(p.get("name") or "")
            btn = tk.Button(
                inner,
                text=f"{'● ' if nm == cur else '   '}{nm} ({p.get('memory_count', 0)})",
                bg="#11324A" if nm == cur else _PILL_BG,
                fg=_FG_CYAN if nm == cur else _FG_MAIN,
                activebackground=_PILL_BG_HOVER,
                activeforeground=_FG_MAIN,
                relief=tk.FLAT,
                bd=0,
                anchor="w",
                font=("Microsoft YaHei UI", 9),
                command=lambda target=nm: self._switch_profile(target),
            )
            btn.pack(fill=tk.X, pady=1)
        win.update_idletasks()
        pw = max(140, win.winfo_reqwidth())
        ph = win.winfo_reqheight()
        _, _, dx, dy = self._layout_positions()
        win.geometry(f"{pw}x{ph}+{dx}+{dy + self._dock_h + self._drawer_h + int(round(12 * self._scale))}")
        self._profile_win = win

    def _switch_profile(self, name: str) -> None:
        self._close_profile_popup()
        res = self.bridge.switch_profile(name)
        if res.get("ok"):
            self._items.clear()
            self._last_seq = 0
            self._scroll_px = 0.0
            self._dirty = True
            self._toggle_drawer(False)
            self.render_now()

    def _start_drag_from_cursor(self) -> None:
        if sys.platform != "win32":
            return
        pt = _POINT()
        if not _U32.GetCursorPos(ctypes.byref(pt)):
            return
        self._drag_origin = (int(pt.x), int(pt.y), self._anchor_right, self._anchor_top)
        self._drag_step()

    def _drag_step(self) -> None:
        if not self._alive or self._drag_origin is None or sys.platform != "win32":
            self._drag_origin = None
            return
        if not (_U32.GetAsyncKeyState(0x01) & 0x8000):  # VK_LBUTTON
            self._drag_origin = None
            return
        pt = _POINT()
        if _U32.GetCursorPos(ctypes.byref(pt)):
            px0, py0, ar0, at0 = self._drag_origin
            self._anchor_right = ar0 + (int(pt.x) - px0)
            self._anchor_top = at0 + (int(pt.y) - py0)
            self._apply_geometry()
        self.root.after(10, self._drag_step)

    def _on_wheel(self, delta: int) -> None:
        self._scroll_px += (delta / 120.0) * 42.0 * self._scale
        self._scroll_px = max(0.0, self._scroll_px)
        self._dirty = True
        self.render_now()

    def render_now(self) -> None:
        if self.stream is not None:
            self._scroll_px = self.stream.render(
                self._items,
                opacity=self.opacity,
                show_inner=self.show_inner,
                collapsed=self.collapsed,
                scroll_offset_px=self._scroll_px,
            )
        self._dirty = False

    def _tick(self) -> None:
        if not self._alive or self.root is None:
            return
        try:
            res = self.bridge.poll_events(self._last_seq, self._session_id)
            if res:
                is_llm = bool(res.get("is_llm"))
                pname = str(res.get("profile_name") or "")
                pen = bool(res.get("profiles_enabled"))
                if is_llm != self._is_llm or pname != self._profile_name or pen != self._profiles_enabled:
                    self._is_llm = is_llm
                    self._profile_name = pname
                    self._profiles_enabled = pen
                    self._redraw_dock()
                    self._redraw_drawer()
                if res.get("reset"):
                    self._items.clear()
                    self._last_seq = 0
                    self._scroll_px = 0.0
                    self._dirty = True
                self._session_id = str(res.get("session_id") or "")
                new_evs = res.get("events") or []
                if new_evs:
                    self._items.extend(new_evs)
                    if len(self._items) > 120:
                        self._items = self._items[-120:]
                    self._dirty = True
                self._last_seq = int(res.get("last_seq", self._last_seq))
        except Exception:
            pass

        if self.passthrough and self.stream is not None and sys.platform == "win32":
            alt_down = bool(_U32.GetAsyncKeyState(_VK_MENU) & 0x8000)
            if alt_down != self._alt_temp_active:
                self._alt_temp_active = alt_down
                self.stream.set_passthrough(not alt_down)

        if self._dirty:
            self.render_now()
        self.root.after(80, self._tick)

    def close(self) -> None:
        self._alive = False
        self._close_profile_popup()
        if self.stream is not None:
            try:
                self.stream.destroy()
            except Exception:
                pass
            self.stream = None
        if self.drawer is not None:
            try:
                self.drawer.destroy()
            except Exception:
                pass
            self.drawer = None
        if self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
            self.root = None

    def run(self) -> int:
        import tkinter as tk

        _enable_dpi_awareness()
        root = tk.Tk()
        self.root = root
        root.title("MSub")
        root.configure(bg=_COLOR_KEY)
        root.attributes("-transparentcolor", _COLOR_KEY)
        root.attributes("-topmost", self.always_on_top)
        root.attributes("-alpha", max(0.35, self.opacity))
        root.update_idletasks()
        self.hwnd_dock = int(_U32.GetAncestor(wintypes.HWND(root.winfo_id()), 2) or root.winfo_id()) if sys.platform == "win32" else int(root.winfo_id())
        if sys.platform == "win32":
            _make_hwnd_frameless_focusable(self.hwnd_dock)
        self._scale = _get_window_scale(self.hwnd_dock)
        sc = self._scale

        self._stream_w = int(round(336 * sc))
        self._dock_w = int(round(316 * sc))
        self._dock_h = int(round(40 * sc))
        self._drawer_h = int(round(74 * sc))

        wa_l, wa_t, wa_r, wa_b = _get_work_area()
        del wa_l, wa_b
        self._anchor_right = wa_r - int(round(12 * sc))
        self._anchor_top = wa_t + int(round(40 * sc))
        self._dock_hover = ""
        self._entry_focused = False
        self._build_dock_chips()

        # Init metadata from bridge
        init_info = self.bridge.get_init()
        self._session_id = str(init_info.get("session_id") or "")
        self._is_llm = bool(init_info.get("is_llm"))
        self._profile_name = str(init_info.get("profile_name") or "")
        self._profiles_enabled = bool(init_info.get("profiles_enabled"))
        self._lab_url = str(init_info.get("lab_url") or "")

        # Rounded stadium input capsule
        c = tk.Canvas(root, width=self._dock_w, height=self._dock_h, bg=_COLOR_KEY, highlightthickness=0, bd=0)
        c.pack(fill=tk.BOTH, expand=True)
        self._dock_canvas = c

        chips_left = self._dock_chips[-1][1] if self._dock_chips else self._dock_w - 100 * sc
        entry_x = int(round(40 * sc))
        entry_w = max(80, int(chips_left - entry_x - 6 * sc))
        entry_h = int(round(24 * sc))
        # Direct child of root (not canvas create_window) so _redraw_dock()'s delete("all") never unmaps it!
        entry = tk.Entry(
            root,
            bg=_PILL_BG,
            fg=_FG_MAIN,
            insertbackground="#38BDF8",
            insertwidth=2,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            font=("Microsoft YaHei UI", 10),
        )
        entry.place(x=entry_x, y=(self._dock_h - entry_h) // 2, width=entry_w, height=entry_h)
        entry.lift()
        self._entry = entry

        def _send(_ev: Any = None) -> str:
            txt = entry.get().strip()
            if txt:
                entry.delete(0, tk.END)
                self.bridge.send_message(txt)
            return "break"

        def _on_entry_click(_ev: Any = None) -> None:
            if sys.platform == "win32" and self.hwnd_dock:
                try:
                    _U32.SetForegroundWindow(wintypes.HWND(self.hwnd_dock))
                except Exception:
                    pass
            entry.focus_set()

        entry.bind("<Return>", _send)
        entry.bind("<Button-1>", _on_entry_click)
        entry.bind("<FocusIn>", lambda _e: (setattr(self, "_entry_focused", True), self._redraw_dock()))
        entry.bind("<FocusOut>", lambda _e: (setattr(self, "_entry_focused", False), self._redraw_dock()))

        def _dock_hit(x: float) -> str:
            if x <= 38 * sc:
                return "drag"
            for key, x0, x1, *_ in self._dock_chips:
                if x0 <= x <= x1:
                    return key
            return ""

        def _on_dock_move(ev: Any) -> None:
            hit = _dock_hit(ev.x)
            hov = hit if hit not in ("drag", "") else ""
            if hov != self._dock_hover:
                self._dock_hover = hov
                c.configure(cursor="hand2" if hov else ("fleur" if hit == "drag" else ""))
                self._redraw_dock()

        def _on_dock_down(ev: Any) -> None:
            hit = _dock_hit(ev.x)
            if hit == "drag":
                self._start_drag_from_cursor()
            elif hit == "pass":
                self._toggle_passthrough()
            elif hit == "drawer":
                self._toggle_drawer()
            elif hit == "fold":
                self._toggle_collapsed()
            elif hit == "close":
                self.close()
            else:
                self._activate_entry()

        c.bind("<Motion>", _on_dock_move)
        c.bind("<Leave>", lambda _e: (setattr(self, "_dock_hover", ""), self._redraw_dock()))
        c.bind("<Button-1>", _on_dock_down)

        # Custom borderless micro-drawer
        drawer = tk.Toplevel(root)
        drawer.overrideredirect(True)
        drawer.configure(bg=_COLOR_KEY)
        drawer.attributes("-transparentcolor", _COLOR_KEY)
        drawer.attributes("-topmost", self.always_on_top)
        drawer.attributes("-alpha", max(0.45, self.opacity))
        drawer.withdraw()
        self.drawer = drawer
        dc = tk.Canvas(drawer, width=self._dock_w, height=self._drawer_h, bg=_COLOR_KEY, highlightthickness=0, bd=0)
        dc.pack(fill=tk.BOTH, expand=True)
        self._dr_canvas = dc
        self._slider_bounds = (46 * sc, self._dock_w - 94 * sc)
        self._sliding = False

        def _update_slider(x: float) -> None:
            sx0, sx1 = self._slider_bounds
            frac = _clamp((x - sx0) / max(1.0, sx1 - sx0), 0.0, 1.0)
            self._set_opacity(0.25 + 0.75 * frac)

        def _on_dr_down(ev: Any) -> None:
            ry1 = 20 * sc
            sx0, sx1 = self._slider_bounds
            if abs(ev.y - ry1) <= 12 * sc and sx0 - 6 <= ev.x <= sx1 + 6:
                self._sliding = True
                _update_slider(ev.x)
                return
            px0, px1 = self._dock_w - 48 * sc, self._dock_w - 12 * sc
            if abs(ev.y - ry1) <= 12 * sc and px0 <= ev.x <= px1:
                self._toggle_topmost()
                return
            ry2 = 52 * sc
            if abs(ev.y - ry2) <= 14 * sc:
                for key, x0, x1, *_ in self._drawer_tool_chips(time.monotonic() < self._reset_armed_until):
                    if x0 <= ev.x <= x1:
                        if key == "inner":
                            self.show_inner = not self.show_inner
                            self._dirty = True
                            self._redraw_drawer()
                        elif key == "env":
                            self._open_profile_popup()
                        elif key == "clip":
                            self.bridge.capture_clip(300_000, True)
                        elif key == "lab":
                            self.bridge.open_lab()
                        elif key == "reset":
                            if time.monotonic() < self._reset_armed_until:
                                self._reset_armed_until = 0.0
                                self.bridge.reset_session()
                                self._items.clear()
                                self._last_seq = 0
                                self._scroll_px = 0.0
                                self._dirty = True
                            else:
                                self._reset_armed_until = time.monotonic() + 3.0
                                root.after(3050, self._redraw_drawer)
                            self._redraw_drawer()
                        return

        dc.bind("<Button-1>", _on_dr_down)
        dc.bind("<B1-Motion>", lambda ev: _update_slider(ev.x) if self._sliding else None)
        dc.bind("<ButtonRelease-1>", lambda _ev: setattr(self, "_sliding", False))

        # GDI+ per-pixel feathered message stream window
        sx, sy, _, _ = self._layout_positions()
        stream_h = int(round((40 if self.collapsed else 290) * sc))
        self.stream = _GdiPlusStreamSurface(
            sx,
            sy,
            self._stream_w,
            stream_h,
            sc,
            on_wheel=self._on_wheel,
            on_drag_start=self._start_drag_from_cursor,
        )
        self.hwnd_stream = self.stream.hwnd
        self.stream.set_always_on_top(self.always_on_top)
        self.stream.set_passthrough(self.passthrough)

        self._apply_geometry()
        self._redraw_dock()
        self._tick()
        root.after(60, self._activate_entry)

        if self._on_ready_probe is not None:
            def _run_probe() -> None:
                try:
                    self._on_ready_probe(self)
                finally:
                    if self._auto_close_ms is None:
                        self.close()

            root.after(180, _run_probe)
        if self._auto_close_ms is not None:
            root.after(int(self._auto_close_ms), self.close)

        try:
            root.mainloop()
        finally:
            self.close()
        return 0


def run_edge_whisper_hud(
    bridge: DesktopChatBridge,
    *,
    opacity: float = 0.82,
    always_on_top: bool = True,
    passthrough: bool = False,
    auto_close_ms: int | None = None,
    on_ready_probe: Callable[[EdgeWhisperHUD], None] | None = None,
) -> int:
    """Launch the Edition D ('侧缘微光 HUD') desktop chat overlay on Windows."""
    hud = EdgeWhisperHUD(
        bridge,
        opacity=opacity,
        always_on_top=always_on_top,
        passthrough=passthrough,
        auto_close_ms=auto_close_ms,
        on_ready_probe=on_ready_probe,
    )
    return hud.run()
