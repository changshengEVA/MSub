"""Dual-resolution screen capturer (Win32 GDI) and synthetic test desktop canvas.

Provides genuine physical Shannon asymmetry between:
- Low-resolution full-screen peripheral overview (640x360, small text intentionally blurred)
- 1:1 native-pixel foveal crop centered at gaze (gx, gy) (default 420x420)
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import struct
import sys
import zlib
from typing import Any

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _USER32 = ctypes.WinDLL("user32")
    _GDI32 = ctypes.WinDLL("gdi32")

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

    _USER32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _USER32.GetSystemMetrics.restype = ctypes.c_int
    _USER32.GetDC.argtypes = [wintypes.HWND]
    _USER32.GetDC.restype = wintypes.HDC
    _USER32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _USER32.ReleaseDC.restype = ctypes.c_int

    _GDI32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _GDI32.CreateCompatibleDC.restype = wintypes.HDC
    _GDI32.DeleteDC.argtypes = [wintypes.HDC]
    _GDI32.DeleteDC.restype = wintypes.BOOL
    _GDI32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _GDI32.SelectObject.restype = wintypes.HGDIOBJ
    _GDI32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _GDI32.DeleteObject.restype = wintypes.BOOL
    _GDI32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    _GDI32.CreateDIBSection.restype = wintypes.HBITMAP
    _GDI32.BitBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    ]
    _GDI32.BitBlt.restype = wintypes.BOOL
    _GDI32.SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
    _GDI32.SetStretchBltMode.restype = ctypes.c_int
    _GDI32.StretchBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    ]
    _GDI32.StretchBlt.restype = wintypes.BOOL

try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


def encode_rgb_png(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Encode packed 24-bit RGB bytes into PNG (uses PIL fast path when available)."""
    if _HAS_PIL:
        buf = io.BytesIO()
        Image.frombytes("RGB", (width, height), rgb_bytes).save(buf, format="PNG", optimize=False)
        return buf.getvalue()
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        start = y * stride
        raw.extend(rgb_bytes[start : start + stride])

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + _chunk(b"IEND", b"")


def _to_data_uri(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _clamp_fovea_box(width: int, height: int, gaze_xy: tuple[float, float], fovea_size: int) -> tuple[int, int, int, int]:
    fw = max(1, min(width, int(fovea_size)))
    fh = max(1, min(height, int(fovea_size)))
    cx = int(round(max(0.0, min(1.0, gaze_xy[0])) * width))
    cy = int(round(max(0.0, min(1.0, gaze_xy[1])) * height))
    x0 = max(0, min(width - fw, cx - fw // 2))
    y0 = max(0, min(height - fh, cy - fh // 2))
    return (x0, y0, x0 + fw, y0 + fh)


def resolve_dual_res_geometry(
    width: int,
    height: int,
    overview_size: tuple[int, int] = (640, 360),
    fovea_size: int = 420,
    *,
    adaptive: bool = False,
) -> tuple[tuple[int, int], int]:
    """Compute effective (overview_size, fovea_size) preserving peripheral-blur vs 1:1 fovea."""
    w = max(1, int(width))
    h = max(1, int(height))
    ov_w = max(1, int(overview_size[0]))
    ov_h = max(1, int(overview_size[1]))
    fv = max(1, int(fovea_size))
    if not adaptive:
        return (ov_w, ov_h), fv

    # Preserve genuine peripheral downsampling across 1080p / 720p / 480p camera feeds.
    # For frames whose height/width are <= overview target (e.g. 640x480), downsample ~2x linearly.
    if w <= ov_w or h <= ov_h:
        eff_ov_w = max(64, w // 2)
        eff_ov_h = max(48, h // 2)
    else:
        aspect = w / h
        target_aspect = ov_w / ov_h
        if aspect >= target_aspect:
            eff_ov_w = ov_w
            eff_ov_h = max(48, int(round(ov_w / aspect)))
        else:
            eff_ov_h = ov_h
            eff_ov_w = max(64, int(round(ov_h * aspect)))
        # Ensure we stay bounded inside (ov_w, ov_h) and genuinely smaller than native frame.
        eff_ov_w = min(eff_ov_w, ov_w, max(64, w // 2))
        eff_ov_h = min(eff_ov_h, ov_h, max(48, h // 2))

    # Keep fovea roughly 40% of the shortest dimension at 1:1 native pixels (bounded by fovea_size).
    eff_fv = min(fv, min(w, h), max(160, int(round(min(w, h) * 0.40))))
    return (eff_ov_w, eff_ov_h), eff_fv


def _bgra_to_rgb_bytes(bgra_bytes: bytes, width: int, height: int) -> bytes:
    """Convert tightly packed top-down 32-bit BGRA/BGRX bytes into 24-bit RGB bytes."""
    if _HAS_PIL:
        return Image.frombytes("RGBA", (width, height), bgra_bytes, "raw", "BGRA").convert("RGB").tobytes()
    rgb = bytearray(width * height * 3)
    rgb[0::3] = bgra_bytes[2::4]
    rgb[1::3] = bgra_bytes[1::4]
    rgb[2::3] = bgra_bytes[0::4]
    return bytes(rgb)


def _compute_grid_luma_bgra(
    bgra_bytes: bytes,
    width: int,
    height: int,
    cols: int,
    rows: int,
    *,
    step: int = 4,
) -> list[float]:
    """Compute grid cell mean luma directly from tightly packed 32-bit top-down BGRA/BGRX bytes."""
    lumas: list[float] = []
    stride = width * 4
    s = max(1, int(step))
    for r in range(rows):
        y0 = (r * height) // rows
        y1 = ((r + 1) * height) // rows
        for c in range(cols):
            x0 = (c * width) // cols
            x1 = ((c + 1) * width) // cols
            acc = 0.0
            cnt = 0
            for y in range(y0, y1, s):
                row_off = y * stride
                for x in range(x0, x1, s):
                    idx = row_off + x * 4
                    acc += 0.114 * bgra_bytes[idx] + 0.587 * bgra_bytes[idx + 1] + 0.299 * bgra_bytes[idx + 2]
                    cnt += 1
            lumas.append(acc / max(1, cnt))
    return lumas


def _compute_grid_luma_rgb(rgb_bytes: bytes, width: int, height: int, cols: int, rows: int) -> list[float]:
    lumas: list[float] = []
    stride = width * 3
    for r in range(rows):
        y0 = (r * height) // rows
        y1 = ((r + 1) * height) // rows
        for c in range(cols):
            x0 = (c * width) // cols
            x1 = ((c + 1) * width) // cols
            step_y = max(1, (y1 - y0) // 12)
            step_x = max(1, (x1 - x0) // 12)
            acc = 0.0
            cnt = 0
            for y in range(y0, y1, step_y):
                row_off = y * stride
                for x in range(x0, x1, step_x):
                    idx = row_off + x * 3
                    acc += 0.299 * rgb_bytes[idx] + 0.587 * rgb_bytes[idx + 1] + 0.114 * rgb_bytes[idx + 2]
                    cnt += 1
            lumas.append(acc / max(1, cnt))
    return lumas


def _build_dual_res_from_rgb(
    rgb_bytes: bytes,
    width: int,
    height: int,
    gaze_xy: tuple[float, float],
    *,
    overview_size: tuple[int, int] = (640, 360),
    fovea_size: int = 420,
    grid_shape: tuple[int, int] = (4, 3),
    include_grid_patches: bool = False,
) -> DualResFrame:
    fbox = _clamp_fovea_box(width, height, gaze_xy, fovea_size)
    ov_w, ov_h = overview_size
    cols, rows = grid_shape
    patch_uris: dict[tuple[int, int], str] = {}

    if _HAS_PIL:
        full_img = Image.frombytes("RGB", (width, height), rgb_bytes)
        ov_img = full_img.resize((ov_w, ov_h), resample=Image.Resampling.BILINEAR)
        fv_img = full_img.crop(fbox)

        ov_buf = io.BytesIO()
        ov_img.save(ov_buf, format="PNG")
        ov_png = ov_buf.getvalue()

        fv_buf = io.BytesIO()
        fv_img.save(fv_buf, format="PNG")
        fv_png = fv_buf.getvalue()

        if include_grid_patches:
            for r in range(rows):
                y0 = (r * height) // rows
                y1 = ((r + 1) * height) // rows
                for c in range(cols):
                    x0 = (c * width) // cols
                    x1 = ((c + 1) * width) // cols
                    p_img = full_img.crop((x0, y0, x1, y1)).resize((224, 168), resample=Image.Resampling.BILINEAR)
                    p_buf = io.BytesIO()
                    p_img.save(p_buf, format="PNG")
                    patch_uris[(c, r)] = _to_data_uri(p_buf.getvalue())
    else:
        # Nearest-neighbor pure stdlib fallback.
        ov_rgb = bytearray(ov_w * ov_h * 3)
        for y in range(ov_h):
            sy = (y * height) // ov_h
            for x in range(ov_w):
                sx = (x * width) // ov_w
                si = (sy * width + sx) * 3
                di = (y * ov_w + x) * 3
                ov_rgb[di : di + 3] = rgb_bytes[si : si + 3]
        ov_png = encode_rgb_png(ov_w, ov_h, bytes(ov_rgb))

        fx0, fy0, fx1, fy1 = fbox
        fw = fx1 - fx0
        fh = fy1 - fy0
        fv_rgb = bytearray(fw * fh * 3)
        for y in range(fh):
            src_start = ((fy0 + y) * width + fx0) * 3
            dst_start = y * fw * 3
            fv_rgb[dst_start : dst_start + fw * 3] = rgb_bytes[src_start : src_start + fw * 3]
        fv_png = encode_rgb_png(fw, fh, bytes(fv_rgb))

    grid_luma = _compute_grid_luma_rgb(rgb_bytes, width, height, cols, rows)
    return DualResFrame(
        width=width,
        height=height,
        gaze_xy=(float(gaze_xy[0]), float(gaze_xy[1])),
        fovea_box_px=fbox,
        overview_size=overview_size,
        overview_png=ov_png,
        overview_data_uri=_to_data_uri(ov_png),
        fovea_png=fv_png,
        fovea_data_uri=_to_data_uri(fv_png),
        grid_patch_uris=patch_uris,
        grid_luma=grid_luma,
    )


@dataclass(frozen=True)
class DualResFrame:
    """Dual-resolution retinal capture (low-res overview + 1:1 foveal crop)."""

    width: int
    height: int
    gaze_xy: tuple[float, float]
    fovea_box_px: tuple[int, int, int, int]
    overview_size: tuple[int, int]
    overview_png: bytes
    overview_data_uri: str
    fovea_png: bytes
    fovea_data_uri: str
    grid_patch_uris: dict[tuple[int, int], str] = field(default_factory=dict)
    grid_luma: list[float] = field(default_factory=list)


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class Win32ScreenCapturer:
    """Zero-dependency Windows GDI screen capturer producing dual-resolution frames."""

    def __init__(
        self,
        *,
        overview_size: tuple[int, int] = (640, 360),
        fovea_size: int = 420,
        grid_shape: tuple[int, int] = (4, 3),
    ) -> None:
        self.overview_size = overview_size
        self.fovea_size = int(fovea_size)
        self.grid_shape = grid_shape
        if sys.platform == "win32":
            _enable_dpi_awareness()

    def capture(
        self,
        gaze_xy: tuple[float, float],
        *,
        include_grid_patches: bool = False,
    ) -> DualResFrame:
        if sys.platform != "win32":
            raise RuntimeError("Win32ScreenCapturer requires Windows")

        width = max(1, int(_USER32.GetSystemMetrics(0)))
        height = max(1, int(_USER32.GetSystemMetrics(1)))

        hdc_screen = _USER32.GetDC(None)
        if not hdc_screen:
            raise RuntimeError("GetDC(NULL) failed")
        hdc_mem = None
        hbmp = None
        old_obj = None
        try:
            hdc_mem = _GDI32.CreateCompatibleDC(hdc_screen)
            if not hdc_mem:
                raise RuntimeError("CreateCompatibleDC failed")
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = width
            bmi.bmiHeader.biHeight = -height  # top-down DIB
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = 0  # BI_RGB
            bits = ctypes.c_void_p()
            hbmp = _GDI32.CreateDIBSection(hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
            if not hbmp or not bits.value:
                raise RuntimeError("CreateDIBSection failed")
            old_obj = _GDI32.SelectObject(hdc_mem, hbmp)
            SRCCOPY = 0x00CC0020
            if not _GDI32.BitBlt(hdc_mem, 0, 0, width, height, hdc_screen, 0, 0, SRCCOPY):
                raise RuntimeError("BitBlt failed")
            raw_bgra = ctypes.string_at(bits.value, width * height * 4)
        finally:
            if hdc_mem is not None and old_obj is not None:
                _GDI32.SelectObject(hdc_mem, old_obj)
            if hbmp is not None:
                _GDI32.DeleteObject(hbmp)
            if hdc_mem is not None:
                _GDI32.DeleteDC(hdc_mem)
            _USER32.ReleaseDC(None, hdc_screen)

        if _HAS_PIL:
            img = Image.frombytes("RGBA", (width, height), raw_bgra, "raw", "BGRA").convert("RGB")
            rgb_bytes = img.tobytes()
        else:
            rgb = bytearray(width * height * 3)
            rgb[0::3] = raw_bgra[2::4]
            rgb[1::3] = raw_bgra[1::4]
            rgb[2::3] = raw_bgra[0::4]
            rgb_bytes = bytes(rgb)

        return _build_dual_res_from_rgb(
            rgb_bytes,
            width,
            height,
            gaze_xy,
            overview_size=self.overview_size,
            fovea_size=self.fovea_size,
            grid_shape=self.grid_shape,
            include_grid_patches=include_grid_patches,
        )

    def sample_grid_luma(self) -> list[float]:
        """Fast ~5ms peripheral luma probe via GDI StretchBlt into a tiny 160x90 DIB."""
        if sys.platform != "win32":
            raise RuntimeError("Win32ScreenCapturer requires Windows")

        sw = max(1, int(_USER32.GetSystemMetrics(0)))
        sh = max(1, int(_USER32.GetSystemMetrics(1)))
        tw, th = 160, 90

        hdc_screen = _USER32.GetDC(None)
        if not hdc_screen:
            raise RuntimeError("GetDC(NULL) failed")
        hdc_mem = None
        hbmp = None
        old_obj = None
        try:
            hdc_mem = _GDI32.CreateCompatibleDC(hdc_screen)
            if not hdc_mem:
                raise RuntimeError("CreateCompatibleDC failed")
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = tw
            bmi.bmiHeader.biHeight = -th  # top-down
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = 0  # BI_RGB
            bits = ctypes.c_void_p()
            hbmp = _GDI32.CreateDIBSection(hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
            if not hbmp or not bits.value:
                raise RuntimeError("CreateDIBSection failed")
            old_obj = _GDI32.SelectObject(hdc_mem, hbmp)
            _GDI32.SetStretchBltMode(hdc_mem, 3)  # COLORONCOLOR
            if not _GDI32.StretchBlt(hdc_mem, 0, 0, tw, th, hdc_screen, 0, 0, sw, sh, 0x00CC0020):
                raise RuntimeError("StretchBlt failed")
            bgra = ctypes.string_at(bits.value, tw * th * 4)
        finally:
            if hdc_mem is not None and old_obj is not None:
                _GDI32.SelectObject(hdc_mem, old_obj)
            if hbmp is not None:
                _GDI32.DeleteObject(hbmp)
            if hdc_mem is not None:
                _GDI32.DeleteDC(hdc_mem)
            _USER32.ReleaseDC(None, hdc_screen)

        cols, rows = self.grid_shape
        lumas: list[float] = []
        stride = tw * 4
        for r in range(rows):
            y0 = (r * th) // rows
            y1 = ((r + 1) * th) // rows
            for c in range(cols):
                x0 = (c * tw) // cols
                x1 = ((c + 1) * tw) // cols
                acc = 0.0
                cnt = 0
                for y in range(y0, y1, 2):
                    roff = y * stride
                    for x in range(x0, x1, 2):
                        i = roff + x * 4
                        acc += 0.114 * bgra[i] + 0.587 * bgra[i + 1] + 0.299 * bgra[i + 2]
                        cnt += 1
                lumas.append(acc / max(1, cnt))
        return lumas


def _load_pil_font(size: int) -> Any:
    if not _HAS_PIL:
        return None
    for candidate in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


@dataclass
class CanvasCard:
    """Synthetic colored UI card placed at normalized screen coordinates."""

    center_xy: tuple[float, float]
    size_px: tuple[int, int]
    color_rgb: tuple[int, int, int]
    small_text: str = ""
    text_size_px: int = 12


class SyntheticDesktopCanvas:
    """Synthetic 1920x1080 desktop scene exposing real peripheral-blur vs 1:1 foveal sharpness."""

    def __init__(
        self,
        *,
        width: int = 1920,
        height: int = 1080,
        bg_rgb: tuple[int, int, int] = (20, 24, 34),
        overview_size: tuple[int, int] = (640, 360),
        fovea_size: int = 420,
        grid_shape: tuple[int, int] = (4, 3),
        cards: list[CanvasCard] | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.bg_rgb = bg_rgb
        self.overview_size = overview_size
        self.fovea_size = int(fovea_size)
        self.grid_shape = grid_shape
        self.cards: list[CanvasCard] = list(cards) if cards is not None else []
        self._rgb_cache: bytes | None = None

    def set_cards(self, cards: list[CanvasCard]) -> None:
        self.cards = list(cards)
        self._rgb_cache = None

    def render_rgb(self) -> bytes:
        if self._rgb_cache is not None:
            return self._rgb_cache
        if _HAS_PIL:
            img = Image.new("RGB", (self.width, self.height), self.bg_rgb)
            draw = ImageDraw.Draw(img)
            # Draw subtle background grid lines for realistic desktop texture.
            grid_col = (34, 40, 56)
            for x in range(0, self.width, 160):
                draw.line([(x, 0), (x, self.height)], fill=grid_col, width=1)
            for y in range(0, self.height, 120):
                draw.line([(0, y), (self.width, y)], fill=grid_col, width=1)

            for card in self.cards:
                cx = int(round(card.center_xy[0] * self.width))
                cy = int(round(card.center_xy[1] * self.height))
                cw, ch = card.size_px
                x0 = max(0, cx - cw // 2)
                y0 = max(0, cy - ch // 2)
                x1 = min(self.width, cx + cw // 2)
                y1 = min(self.height, cy + ch // 2)
                draw.rectangle([x0, y0, x1, y1], fill=card.color_rgb, outline=(255, 255, 255), width=2)
                if card.small_text:
                    font = _load_pil_font(card.text_size_px)
                    draw.text((x0 + 18, cy - card.text_size_px // 2), card.small_text, fill=(255, 255, 255), font=font)
            rgb = img.tobytes()
        else:
            buf = bytearray(self.bg_rgb * (self.width * self.height))
            for card in self.cards:
                cx = int(round(card.center_xy[0] * self.width))
                cy = int(round(card.center_xy[1] * self.height))
                cw, ch = card.size_px
                x0 = max(0, cx - cw // 2)
                y0 = max(0, cy - ch // 2)
                x1 = min(self.width, cx + cw // 2)
                y1 = min(self.height, cy + ch // 2)
                fill_row = bytes(card.color_rgb) * (x1 - x0)
                for y in range(y0, y1):
                    idx = (y * self.width + x0) * 3
                    buf[idx : idx + len(fill_row)] = fill_row
            rgb = bytes(buf)
        self._rgb_cache = rgb
        return rgb

    def capture(
        self,
        gaze_xy: tuple[float, float],
        *,
        include_grid_patches: bool = False,
    ) -> DualResFrame:
        return _build_dual_res_from_rgb(
            self.render_rgb(),
            self.width,
            self.height,
            gaze_xy,
            overview_size=self.overview_size,
            fovea_size=self.fovea_size,
            grid_shape=self.grid_shape,
            include_grid_patches=include_grid_patches,
        )

    def sample_grid_luma(self) -> list[float]:
        cols, rows = self.grid_shape
        return _compute_grid_luma_rgb(self.render_rgb(), self.width, self.height, cols, rows)
