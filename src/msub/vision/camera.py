"""Single-channel camera monitor capturer (Windows Media Foundation) and offline test monitor.

Abstracts a live camera feed as an isomorphic "Monitor Screen" producing the exact same
DualResFrame (blurred peripheral overview + 1:1 native-pixel foveal crop + 4x3 grid luma)
and thread-safe BGRA snapshot stream consumed by DesktopVisionController and CameraMonitorHUD.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time
from typing import Any
import uuid

from msub.vision.capture import (
    CanvasCard,
    DualResFrame,
    SyntheticDesktopCanvas,
    _bgra_to_rgb_bytes,
    _build_dual_res_from_rgb,
    _compute_grid_luma_bgra,
    resolve_dual_res_geometry,
)

try:
    import cv2 as _cv2  # type: ignore[import-not-found]
except ImportError:
    _cv2 = None

_MF_VERSION = 0x00020070
_MFSTARTUP_FULL = 0
_COINIT_MULTITHREADED = 0
_MF_SOURCE_READER_FIRST_VIDEO_STREAM = 0xFFFFFFFC
_MF_SOURCE_READERF_ERROR = 0x00000001
_MF_SOURCE_READERF_ENDOFSTREAM = 0x00000002
_MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED = 0x00000020
_VT_I8 = 20

# Verified Windows SDK 10.0.26100.0 COM vtable indices.
_VT_QUERY_INTERFACE = 0
_VT_RELEASE = 2
_VT_ATTR_GET_UINT32 = 7
_VT_ATTR_GET_UINT64 = 8
_VT_ATTR_GET_GUID = 10
_VT_ATTR_GET_ALLOC_STRING = 13
_VT_ATTR_SET_UINT32 = 21
_VT_ATTR_SET_GUID = 24
_VT_ACTIVATE_OBJECT = 33
_VT_SOURCE_SHUTDOWN = 12
_VT_READER_GET_NATIVE_MT = 5
_VT_READER_GET_CURRENT_MT = 6
_VT_READER_SET_CURRENT_MT = 7
_VT_READER_SET_CURRENT_POS = 8
_VT_READER_READ_SAMPLE = 9
_VT_SAMPLE_GET_BUFFER_BY_INDEX = 40
_VT_SAMPLE_CONVERT_TO_CONTIGUOUS = 41
_VT_BUFFER_LOCK = 3
_VT_BUFFER_UNLOCK = 4
_VT_2DBUF_LOCK2D = 3
_VT_2DBUF_UNLOCK2D = 4

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        @classmethod
        def from_hex(cls, s: str) -> _GUID:
            return cls.from_buffer_copy(uuid.UUID(s).bytes_le)

    class _PROPVARIANT_I8(ctypes.Structure):
        _fields_ = [
            ("vt", wintypes.WORD),
            ("wReserved1", wintypes.WORD),
            ("wReserved2", wintypes.WORD),
            ("wReserved3", wintypes.WORD),
            ("hVal", ctypes.c_int64),
            ("pad", ctypes.c_int64),
        ]

    _OLE32 = ctypes.WinDLL("ole32")
    _MFPLAT = ctypes.WinDLL("mfplat")
    _MF = ctypes.WinDLL("mf")
    _MFREADWRITE = ctypes.WinDLL("mfreadwrite")

    # Configure signatures once at module import time to avoid multi-thread ctypes races.
    _OLE32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    _OLE32.CoInitializeEx.restype = ctypes.c_long
    _OLE32.CoUninitialize.argtypes = []
    _OLE32.CoUninitialize.restype = None
    _OLE32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    _OLE32.CoTaskMemFree.restype = None

    _MFPLAT.MFStartup.argtypes = [wintypes.ULONG, wintypes.DWORD]
    _MFPLAT.MFStartup.restype = ctypes.c_long
    _MFPLAT.MFShutdown.argtypes = []
    _MFPLAT.MFShutdown.restype = ctypes.c_long
    _MFPLAT.MFCreateAttributes.argtypes = [ctypes.POINTER(ctypes.c_void_p), wintypes.UINT]
    _MFPLAT.MFCreateAttributes.restype = ctypes.c_long
    _MFPLAT.MFCreateMediaType.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    _MFPLAT.MFCreateMediaType.restype = ctypes.c_long

    _MF.MFEnumDeviceSources.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
        ctypes.POINTER(wintypes.UINT),
    ]
    _MF.MFEnumDeviceSources.restype = ctypes.c_long

    _MFREADWRITE.MFCreateSourceReaderFromMediaSource.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _MFREADWRITE.MFCreateSourceReaderFromMediaSource.restype = ctypes.c_long
    _MFREADWRITE.MFCreateSourceReaderFromURL.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _MFREADWRITE.MFCreateSourceReaderFromURL.restype = ctypes.c_long

    _MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE = _GUID.from_hex("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
    _MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID = _GUID.from_hex("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
    _MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME = _GUID.from_hex("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
    _MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK = _GUID.from_hex(
        "58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f"
    )
    _MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING = _GUID.from_hex("fb394f3d-ccf1-42ee-bbb3-f9b845d5681d")
    _MF_MT_MAJOR_TYPE = _GUID.from_hex("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
    _MF_MT_SUBTYPE = _GUID.from_hex("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
    _MF_MT_FRAME_SIZE = _GUID.from_hex("1652c33d-d6b2-4012-b834-72030849a37d")
    _MF_MT_FRAME_RATE = _GUID.from_hex("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
    _MF_MT_DEFAULT_STRIDE = _GUID.from_hex("644b4e48-1e02-4516-b0eb-c01ca9d49ac6")
    _MFMediaType_Video = _GUID.from_hex("73646976-0000-0010-8000-00aa00389b71")
    _MFVideoFormat_RGB32 = _GUID.from_hex("00000016-0000-0010-8000-00aa00389b71")
    _IID_IMFMediaSource = _GUID.from_hex("279a808d-aec7-40c8-9c6b-a6b492c78a66")
    _IID_IMF2DBuffer = _GUID.from_hex("7dc9d5f9-9ed9-44ec-9bbf-0600bb589fbb")
    _GUID_NULL = _GUID()

    def _vfn(ptr: ctypes.c_void_p, idx: int, restype: Any, *argtypes: Any) -> Any:
        vtbl_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0]
        vtbl = ctypes.cast(vtbl_ptr, ctypes.POINTER(ctypes.c_void_p))
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[idx])

    def _com_release(ptr: ctypes.c_void_p | None) -> None:
        if ptr is not None and ptr.value:
            try:
                _vfn(ptr, _VT_RELEASE, wintypes.ULONG)(ptr)
            except Exception:
                pass

    def _get_alloc_string(attr_ptr: ctypes.c_void_p, key: _GUID) -> str:
        name_ptr = ctypes.c_wchar_p()
        cch = wintypes.UINT(0)
        hr = _vfn(
            attr_ptr,
            _VT_ATTR_GET_ALLOC_STRING,
            ctypes.c_long,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_wchar_p),
            ctypes.POINTER(wintypes.UINT),
        )(attr_ptr, ctypes.byref(key), ctypes.byref(name_ptr), ctypes.byref(cch))
        if hr != 0 or not name_ptr.value:
            return ""
        try:
            return str(name_ptr.value)
        finally:
            _OLE32.CoTaskMemFree(name_ptr)


@dataclass(frozen=True)
class CameraDeviceInfo:
    """Discovered video capture device descriptor."""

    index: int
    name: str
    symbolic_link: str = ""
    is_virtual: bool = False


@dataclass(frozen=True)
class CameraFrameSnapshot:
    """Immutable top-down 32-bit BGRA frame snapshot from a camera monitor."""

    width: int
    height: int
    bgra_bytes: bytes
    seq: int
    timestamp_s: float


def _is_virtual_camera_name(name: str) -> bool:
    low = str(name or "").lower()
    return ("virtual" in low) or ("虚拟" in low)


def format_mf_error(hr: int, context: str = "打开摄像头") -> str:
    """Format a Windows Media Foundation HRESULT into an actionable Chinese error message."""
    code = int(hr) & 0xFFFFFFFF
    if code == 0x80070005:
        return (
            f"{context}失败（0x80070005 E_ACCESSDENIED）：无摄像头访问权限，"
            "请检查 Windows 设置 -> 隐私和安全性 -> 摄像头权限、物理隐私开关或沙盒限制。"
        )
    if code in (0xC00D3EA2, 0x800700AA, 0xC00D3704):
        return f"{context}失败（0x{code:08X}）：摄像头正被其他程序占用，请关闭占用程序后重试。"
    if code in (0xC00D36B3, 0xC00D36B2):
        return f"{context}失败（0x{code:08X}）：未找到可用的视频流或不支持该视频格式。"
    return f"{context}失败（HRESULT=0x{code:08X}）。"


def _format_device_list(devices: Sequence[CameraDeviceInfo]) -> str:
    if not devices:
        return "（未检测到任何摄像头设备）"
    return "、".join(
        f"[{d.index}] {d.name}{'（虚拟）' if d.is_virtual else ''}" for d in devices
    )


def select_camera_candidates(
    devices: Sequence[CameraDeviceInfo],
    device_spec: str | int | None = None,
) -> list[CameraDeviceInfo]:
    """Order candidate cameras according to device_spec (physical preferred over virtual in auto)."""
    items = list(devices)
    if not items:
        raise RuntimeError("未检测到可用摄像头设备。")

    spec_raw = "" if device_spec is None else str(device_spec).strip()
    if not spec_raw or spec_raw.lower() == "auto":
        physical = [d for d in items if not d.is_virtual]
        virtual = [d for d in items if d.is_virtual]
        return physical + virtual

    # Explicit numeric device index.
    is_int_spec = isinstance(device_spec, int) and not isinstance(device_spec, bool)
    if is_int_spec or spec_raw.isdigit() or (spec_raw.startswith("-") and spec_raw[1:].isdigit()):
        idx = int(device_spec) if is_int_spec else int(spec_raw)
        matched = [d for d in items if d.index == idx]
        if not matched:
            raise RuntimeError(
                f"未找到编号为 {idx} 的摄像头设备。可用设备：{_format_device_list(items)}"
            )
        return matched

    # Case-insensitive friendly name substring match (physical first).
    needle = spec_raw.lower()
    matched = [d for d in items if needle in d.name.lower()]
    if not matched:
        raise RuntimeError(
            f"未找到名称包含 '{spec_raw}' 的摄像头设备。可用设备：{_format_device_list(items)}"
        )
    physical = [d for d in matched if not d.is_virtual]
    virtual = [d for d in matched if d.is_virtual]
    return physical + virtual


def extract_topdown_bgra_from_strided(
    raw_ptr_or_bytes: Any,
    width: int,
    height: int,
    stride: int,
    buf_len: int | None = None,
    *,
    origin_is_top: bool = False,
) -> bytes:
    """Copy a strided (tight, padded, or bottom-up) 32-bit BGRA frame into tight top-down bytes."""
    w = max(1, int(width))
    h = max(1, int(height))
    row_bytes = w * 4
    eff_stride = row_bytes if int(stride) == 0 else int(stride)
    abs_stride = abs(eff_stride)
    if abs_stride < row_bytes:
        raise ValueError(f"Invalid frame stride {eff_stride} for width={w} (row_bytes={row_bytes})")

    if isinstance(raw_ptr_or_bytes, (bytes, bytearray, memoryview)):
        view = memoryview(raw_ptr_or_bytes)
        avail = len(view) if buf_len is None else min(len(view), int(buf_len))
        required = (h - 1) * abs_stride + row_bytes
        if avail < required:
            raise ValueError(f"Frame buffer too short: avail={avail}, required={required}")
        if eff_stride == row_bytes:
            return bytes(view[: row_bytes * h])
        out = bytearray(row_bytes * h)
        if eff_stride > 0:
            for r in range(h):
                src_off = r * eff_stride
                dst_off = r * row_bytes
                out[dst_off : dst_off + row_bytes] = view[src_off : src_off + row_bytes]
        else:
            start_off = 0 if origin_is_top else (h - 1) * abs_stride
            for r in range(h):
                src_off = start_off - r * abs_stride
                dst_off = r * row_bytes
                out[dst_off : dst_off + row_bytes] = view[src_off : src_off + row_bytes]
        return bytes(out)

    # Raw pointer address (int or ctypes pointer value).
    if sys.platform != "win32":
        raise RuntimeError("Pointer-based frame extraction requires Windows")
    addr = int(raw_ptr_or_bytes)
    if not addr:
        raise ValueError("Null frame buffer pointer")
    required = (h - 1) * abs_stride + row_bytes
    if buf_len is not None and int(buf_len) < required:
        raise ValueError(f"Frame buffer too short: avail={int(buf_len)}, required={required}")
    if eff_stride == row_bytes:
        return ctypes.string_at(addr, row_bytes * h)
    out = bytearray(row_bytes * h)
    if eff_stride > 0:
        for r in range(h):
            dst_off = r * row_bytes
            out[dst_off : dst_off + row_bytes] = ctypes.string_at(addr + r * eff_stride, row_bytes)
    else:
        start_addr = addr if origin_is_top else addr + (h - 1) * abs_stride
        for r in range(h):
            dst_off = r * row_bytes
            out[dst_off : dst_off + row_bytes] = ctypes.string_at(start_addr - r * abs_stride, row_bytes)
    return bytes(out)


def _list_mf_devices_raw(keep_activates: bool = False) -> tuple[list[CameraDeviceInfo], list[Any]]:
    p_attr = ctypes.c_void_p()
    hr = _MFPLAT.MFCreateAttributes(ctypes.byref(p_attr), 1)
    if hr != 0:
        raise RuntimeError(format_mf_error(hr, "创建摄像头枚举属性"))
    devices: list[CameraDeviceInfo] = []
    activates: list[Any] = []
    pp_devices = ctypes.POINTER(ctypes.c_void_p)()
    count = wintypes.UINT(0)
    try:
        hr = _vfn(
            p_attr,
            _VT_ATTR_SET_GUID,
            ctypes.c_long,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(_GUID),
        )(
            p_attr,
            ctypes.byref(_MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE),
            ctypes.byref(_MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID),
        )
        if hr != 0:
            raise RuntimeError(format_mf_error(hr, "配置视频采集枚举过滤"))

        hr = _MF.MFEnumDeviceSources(p_attr, ctypes.byref(pp_devices), ctypes.byref(count))
        if hr != 0:
            raise RuntimeError(format_mf_error(hr, "枚举摄像头设备"))

        for i in range(int(count.value)):
            dev_ptr = ctypes.c_void_p(pp_devices[i])
            name = _get_alloc_string(dev_ptr, _MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME) or f"Camera {i}"
            link = _get_alloc_string(
                dev_ptr, _MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK
            )
            devices.append(
                CameraDeviceInfo(
                    index=i,
                    name=name,
                    symbolic_link=link,
                    is_virtual=_is_virtual_camera_name(name),
                )
            )
            if keep_activates:
                activates.append(dev_ptr)
            else:
                _com_release(dev_ptr)
    finally:
        if bool(pp_devices):
            _OLE32.CoTaskMemFree(ctypes.cast(pp_devices, ctypes.c_void_p))
        _com_release(p_attr)
    return devices, activates


def list_camera_devices() -> list[CameraDeviceInfo]:
    """Enumerate available camera devices on the host machine."""
    if sys.platform == "win32":
        hr_co = _OLE32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        did_co_init = hr_co in (0, 1)
        hr_mf = _MFPLAT.MFStartup(_MF_VERSION, _MFSTARTUP_FULL)
        did_mf = hr_mf == 0
        try:
            devices, _ = _list_mf_devices_raw(keep_activates=False)
            return devices
        finally:
            if did_mf:
                try:
                    _MFPLAT.MFShutdown()
                except Exception:
                    pass
            if did_co_init:
                try:
                    _OLE32.CoUninitialize()
                except Exception:
                    pass

    if _cv2 is None:
        return []
    found: list[CameraDeviceInfo] = []
    for idx in range(4):
        cap = _cv2.VideoCapture(idx)
        try:
            if cap is not None and cap.isOpened():
                found.append(CameraDeviceInfo(index=idx, name=f"Camera {idx}", is_virtual=False))
        finally:
            if cap is not None:
                cap.release()
    return found


def _read_media_type_geometry(p_mt: ctypes.c_void_p) -> tuple[int, int, int]:
    fs = ctypes.c_uint64(0)
    hr = _vfn(
        p_mt,
        _VT_ATTR_GET_UINT64,
        ctypes.c_long,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(ctypes.c_uint64),
    )(p_mt, ctypes.byref(_MF_MT_FRAME_SIZE), ctypes.byref(fs))
    if hr != 0:
        raise RuntimeError(format_mf_error(hr, "读取视频帧尺寸"))
    w = int((fs.value >> 32) & 0xFFFFFFFF)
    h = int(fs.value & 0xFFFFFFFF)
    stride_u = wintypes.UINT(0)
    hr_st = _vfn(
        p_mt,
        _VT_ATTR_GET_UINT32,
        ctypes.c_long,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(wintypes.UINT),
    )(p_mt, ctypes.byref(_MF_MT_DEFAULT_STRIDE), ctypes.byref(stride_u))
    stride = int(ctypes.c_int32(stride_u.value).value) if hr_st == 0 else w * 4
    return max(1, w), max(1, h), stride


def _select_preferred_native_type(
    p_reader: ctypes.c_void_p,
    preferred_size: tuple[int, int],
) -> None:
    pref_w, pref_h = max(1, int(preferred_size[0])), max(1, int(preferred_size[1]))
    pref_area = pref_w * pref_h
    best_score: tuple[int, int, float] | None = None
    best_mt: ctypes.c_void_p | None = None

    for ti in range(64):
        p_native = ctypes.c_void_p()
        hr = _vfn(
            p_reader,
            _VT_READER_GET_NATIVE_MT,
            ctypes.c_long,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_void_p),
        )(p_reader, _MF_SOURCE_READER_FIRST_VIDEO_STREAM, ti, ctypes.byref(p_native))
        if hr != 0 or not p_native.value:
            break
        try:
            fs = ctypes.c_uint64(0)
            if _vfn(
                p_native,
                _VT_ATTR_GET_UINT64,
                ctypes.c_long,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_uint64),
            )(p_native, ctypes.byref(_MF_MT_FRAME_SIZE), ctypes.byref(fs)) != 0:
                continue
            w = int((fs.value >> 32) & 0xFFFFFFFF)
            h = int(fs.value & 0xFFFFFFFF)
            if w <= 0 or h <= 0:
                continue
            fr64 = ctypes.c_uint64(0)
            fps = 0.0
            if _vfn(
                p_native,
                _VT_ATTR_GET_UINT64,
                ctypes.c_long,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_uint64),
            )(p_native, ctypes.byref(_MF_MT_FRAME_RATE), ctypes.byref(fr64)) == 0:
                num = (fr64.value >> 32) & 0xFFFFFFFF
                den = fr64.value & 0xFFFFFFFF
                if den > 0:
                    fps = num / den
            area = w * h
            exact = 2 if (w == pref_w and h == pref_h) else (1 if area <= pref_area else 0)
            rank_area = area if area <= pref_area else -area
            score = (exact, rank_area, fps)
            if best_score is None or score > best_score:
                if best_mt is not None:
                    _com_release(best_mt)
                best_mt = p_native
                best_score = score
                p_native = ctypes.c_void_p()
        finally:
            if p_native.value:
                _com_release(p_native)

    if best_mt is not None:
        try:
            _vfn(
                p_reader,
                _VT_READER_SET_CURRENT_MT,
                ctypes.c_long,
                wintypes.DWORD,
                ctypes.c_void_p,
                ctypes.c_void_p,
            )(p_reader, _MF_SOURCE_READER_FIRST_VIDEO_STREAM, None, best_mt)
        finally:
            _com_release(best_mt)


def _configure_reader_rgb32(
    p_reader: ctypes.c_void_p,
    *,
    preferred_size: tuple[int, int],
    is_file_source: bool,
) -> tuple[int, int, int]:
    if not is_file_source:
        _select_preferred_native_type(p_reader, preferred_size)

    p_out = ctypes.c_void_p()
    hr = _MFPLAT.MFCreateMediaType(ctypes.byref(p_out))
    if hr != 0:
        raise RuntimeError(format_mf_error(hr, "创建输出视频格式"))
    try:
        for key, val in ((_MF_MT_MAJOR_TYPE, _MFMediaType_Video), (_MF_MT_SUBTYPE, _MFVideoFormat_RGB32)):
            hr = _vfn(
                p_out,
                _VT_ATTR_SET_GUID,
                ctypes.c_long,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(_GUID),
            )(p_out, ctypes.byref(key), ctypes.byref(val))
            if hr != 0:
                raise RuntimeError(format_mf_error(hr, "设置 RGB32 输出格式属性"))
        hr = _vfn(
            p_reader,
            _VT_READER_SET_CURRENT_MT,
            ctypes.c_long,
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(p_reader, _MF_SOURCE_READER_FIRST_VIDEO_STREAM, None, p_out)
        if hr != 0:
            raise RuntimeError(format_mf_error(hr, "协商 RGB32 视频格式"))
    finally:
        _com_release(p_out)

    p_cur = ctypes.c_void_p()
    hr = _vfn(
        p_reader,
        _VT_READER_GET_CURRENT_MT,
        ctypes.c_long,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
    )(p_reader, _MF_SOURCE_READER_FIRST_VIDEO_STREAM, ctypes.byref(p_cur))
    if hr != 0 or not p_cur.value:
        raise RuntimeError(format_mf_error(hr, "获取当前视频格式"))
    try:
        return _read_media_type_geometry(p_cur)
    finally:
        _com_release(p_cur)


def _read_sample_bgra(
    p_sample: ctypes.c_void_p,
    width: int,
    height: int,
    default_stride: int,
) -> bytes:
    p_buf = ctypes.c_void_p()
    hr = _vfn(
        p_sample,
        _VT_SAMPLE_GET_BUFFER_BY_INDEX,
        ctypes.c_long,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
    )(p_sample, 0, ctypes.byref(p_buf))
    used_2d = False
    try:
        if hr == 0 and p_buf.value:
            p_2d = ctypes.c_void_p()
            hr_2d = _vfn(
                p_buf,
                _VT_QUERY_INTERFACE,
                ctypes.c_long,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            )(p_buf, ctypes.byref(_IID_IMF2DBuffer), ctypes.byref(p_2d))
            if hr_2d == 0 and p_2d.value:
                used_2d = True
                scan0 = ctypes.c_void_p()
                pitch = wintypes.LONG(0)
                locked = False
                try:
                    hr_l = _vfn(
                        p_2d,
                        _VT_2DBUF_LOCK2D,
                        ctypes.c_long,
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(wintypes.LONG),
                    )(p_2d, ctypes.byref(scan0), ctypes.byref(pitch))
                    if hr_l != 0 or not scan0.value:
                        raise RuntimeError(format_mf_error(hr_l, "锁定 2D 视频帧"))
                    locked = True
                    return extract_topdown_bgra_from_strided(
                        scan0.value,
                        width,
                        height,
                        int(pitch.value),
                        origin_is_top=True,
                    )
                finally:
                    if locked:
                        _vfn(p_2d, _VT_2DBUF_UNLOCK2D, ctypes.c_long)(p_2d)
                    _com_release(p_2d)
    finally:
        if used_2d:
            _com_release(p_buf)

    if not used_2d:
        _com_release(p_buf)
        p_contig = ctypes.c_void_p()
        hr_c = _vfn(
            p_sample,
            _VT_SAMPLE_CONVERT_TO_CONTIGUOUS,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_void_p),
        )(p_sample, ctypes.byref(p_contig))
        if hr_c != 0 or not p_contig.value:
            raise RuntimeError(format_mf_error(hr_c, "转换连续视频帧缓冲"))
        p_data = ctypes.c_void_p()
        cb_max = wintypes.DWORD(0)
        cb_cur = wintypes.DWORD(0)
        locked = False
        try:
            hr_l = _vfn(
                p_contig,
                _VT_BUFFER_LOCK,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
            )(p_contig, ctypes.byref(p_data), ctypes.byref(cb_max), ctypes.byref(cb_cur))
            if hr_l != 0 or not p_data.value:
                raise RuntimeError(format_mf_error(hr_l, "锁定视频帧缓冲"))
            locked = True
            return extract_topdown_bgra_from_strided(
                p_data.value,
                width,
                height,
                default_stride,
                buf_len=int(cb_cur.value),
                origin_is_top=False,
            )
        finally:
            if locked:
                _vfn(p_contig, _VT_BUFFER_UNLOCK, ctypes.c_long)(p_contig)
            _com_release(p_contig)
    raise RuntimeError("无法读取视频帧缓冲")


def _resolve_file_url(device: str | int | None) -> str | None:
    if not isinstance(device, str):
        return None
    raw = device.strip()
    if not raw or raw.lower() == "auto" or raw.isdigit():
        return None
    if raw.lower().startswith("file:"):
        return raw
    candidate = Path(raw)
    if candidate.is_file():
        return str(candidate.resolve())
    return None


class Win32CameraCapturer:
    """Zero-dependency Windows Media Foundation single-channel camera monitor capturer."""

    is_camera_monitor: bool = True

    def __init__(
        self,
        device: str | int | None = None,
        *,
        overview_size: tuple[int, int] = (640, 360),
        fovea_size: int = 420,
        grid_shape: tuple[int, int] = (4, 3),
        preferred_size: tuple[int, int] = (1920, 1080),
        startup_timeout_s: float = 5.0,
    ) -> None:
        self.device_spec = device
        self.overview_size = (max(1, int(overview_size[0])), max(1, int(overview_size[1])))
        self.fovea_size = max(1, int(fovea_size))
        self.grid_shape = (max(1, int(grid_shape[0])), max(1, int(grid_shape[1])))
        self.preferred_size = (max(1, int(preferred_size[0])), max(1, int(preferred_size[1])))
        self.startup_timeout_s = max(0.5, float(startup_timeout_s))

        self._lock = threading.Lock()
        self._latest: CameraFrameSnapshot | None = None
        self._seq: int = 0
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._startup_error: RuntimeError | None = None
        self.device_name: str = ""
        self.frame_size: tuple[int, int] = (0, 0)
        self.last_error: str | None = None

    def effective_overview_size(self, width: int, height: int) -> tuple[int, int]:
        ov, _ = resolve_dual_res_geometry(
            width, height, self.overview_size, self.fovea_size, adaptive=True
        )
        return ov

    def effective_fovea_size(self, width: int, height: int) -> int:
        _, fv = resolve_dual_res_geometry(
            width, height, self.overview_size, self.fovea_size, adaptive=True
        )
        return fv

    def latest_frame(self) -> CameraFrameSnapshot | None:
        with self._lock:
            return self._latest

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._ready_event.clear()
        self._startup_error = None
        self.last_error = None
        self._thread = threading.Thread(
            target=self._pump_main,
            name="msub-camera-pump",
            daemon=True,
        )
        self._thread.start()
        if not self._ready_event.wait(timeout=self.startup_timeout_s):
            self.close()
            raise RuntimeError(f"等待摄像头首帧超时（{self.startup_timeout_s:.1f}s）。")
        if self._startup_error is not None:
            err = self._startup_error
            self.close()
            raise err

    def close(self, *, timeout_s: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None

    def _publish_frame(self, width: int, height: int, bgra_bytes: bytes) -> None:
        with self._lock:
            self._seq += 1
            snap = CameraFrameSnapshot(
                width=int(width),
                height=int(height),
                bgra_bytes=bgra_bytes,
                seq=self._seq,
                timestamp_s=time.perf_counter(),
            )
            self._latest = snap
            self.frame_size = (int(width), int(height))

    def _require_snapshot(self) -> CameraFrameSnapshot:
        snap = self.latest_frame()
        if snap is None:
            self.start()
            snap = self.latest_frame()
        if snap is None:
            raise RuntimeError(self.last_error or "摄像头尚未产生可用画面。")
        return snap

    def sample_grid_luma(self) -> list[float]:
        snap = self._require_snapshot()
        cols, rows = self.grid_shape
        return _compute_grid_luma_bgra(snap.bgra_bytes, snap.width, snap.height, cols, rows)

    def capture(
        self,
        gaze_xy: tuple[float, float],
        *,
        include_grid_patches: bool = False,
    ) -> DualResFrame:
        snap = self._require_snapshot()
        rgb_bytes = _bgra_to_rgb_bytes(snap.bgra_bytes, snap.width, snap.height)
        ov_size, fv_size = resolve_dual_res_geometry(
            snap.width,
            snap.height,
            self.overview_size,
            self.fovea_size,
            adaptive=True,
        )
        return _build_dual_res_from_rgb(
            rgb_bytes,
            snap.width,
            snap.height,
            gaze_xy,
            overview_size=ov_size,
            fovea_size=fv_size,
            grid_shape=self.grid_shape,
            include_grid_patches=include_grid_patches,
        )

    def _pump_main(self) -> None:
        try:
            if sys.platform == "win32":
                self._pump_win32_mf()
            else:
                self._pump_cv2_fallback()
        except Exception as exc:
            err = exc if isinstance(exc, RuntimeError) else RuntimeError(f"{type(exc).__name__}: {exc}")
            self.last_error = str(err)
            if not self._ready_event.is_set():
                self._startup_error = err
                self._ready_event.set()

    def _pump_cv2_fallback(self) -> None:
        if _cv2 is None:
            raise RuntimeError("非 Windows 平台需要安装 opencv-python (cv2) 才能读取摄像头。")
        file_url = _resolve_file_url(self.device_spec)
        if file_url is not None:
            target: Any = file_url
            name = Path(file_url).name
        else:
            devices = list_camera_devices()
            candidates = select_camera_candidates(devices, self.device_spec)
            target = candidates[0].index
            name = candidates[0].name
        cap = _cv2.VideoCapture(target)
        if cap is None or not cap.isOpened():
            raise RuntimeError(f"无法打开摄像头/视频源：{target}")
        try:
            self.device_name = name
            while not self._stop_event.is_set():
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    if file_url is not None:
                        cap.set(_cv2.CAP_PROP_POS_FRAMES, 0)
                        time.sleep(0.03)
                        continue
                    raise RuntimeError("摄像头读取帧失败。")
                frame_bgra = _cv2.cvtColor(frame_bgr, _cv2.COLOR_BGR2BGRA)
                h, w = frame_bgra.shape[:2]
                self._publish_frame(int(w), int(h), frame_bgra.tobytes())
                if not self._ready_event.is_set():
                    self._ready_event.set()
                time.sleep(0.033 if file_url is not None else 0.005)
        finally:
            cap.release()

    def _open_mf_session(self) -> tuple[ctypes.c_void_p | None, ctypes.c_void_p, int, int, int, bool]:
        p_reader_attr = ctypes.c_void_p()
        hr = _MFPLAT.MFCreateAttributes(ctypes.byref(p_reader_attr), 2)
        if hr != 0:
            raise RuntimeError(format_mf_error(hr, "创建 SourceReader 属性"))
        try:
            hr = _vfn(
                p_reader_attr,
                _VT_ATTR_SET_UINT32,
                ctypes.c_long,
                ctypes.POINTER(_GUID),
                wintypes.UINT,
            )(p_reader_attr, ctypes.byref(_MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING), 1)
            if hr != 0:
                raise RuntimeError(format_mf_error(hr, "启用视频色彩转换"))

            file_url = _resolve_file_url(self.device_spec)
            if file_url is not None:
                p_reader = ctypes.c_void_p()
                hr = _MFREADWRITE.MFCreateSourceReaderFromURL(
                    file_url, p_reader_attr, ctypes.byref(p_reader)
                )
                if hr != 0 or not p_reader.value:
                    raise RuntimeError(format_mf_error(hr, f"打开视频监视源 '{Path(file_url).name}'"))
                try:
                    w, h, stride = _configure_reader_rgb32(
                        p_reader, preferred_size=self.preferred_size, is_file_source=True
                    )
                except Exception:
                    _com_release(p_reader)
                    raise
                self.device_name = Path(file_url).name
                return None, p_reader, w, h, stride, True

            devices, activates = _list_mf_devices_raw(keep_activates=True)
            try:
                candidates = select_camera_candidates(devices, self.device_spec)
                errors: list[str] = []
                for cand in candidates:
                    act_ptr = activates[cand.index]
                    p_source = ctypes.c_void_p()
                    hr_act = _vfn(
                        act_ptr,
                        _VT_ACTIVATE_OBJECT,
                        ctypes.c_long,
                        ctypes.POINTER(_GUID),
                        ctypes.POINTER(ctypes.c_void_p),
                    )(act_ptr, ctypes.byref(_IID_IMFMediaSource), ctypes.byref(p_source))
                    if hr_act != 0 or not p_source.value:
                        errors.append(format_mf_error(hr_act, f"激活摄像头 [{cand.index}] {cand.name}"))
                        continue
                    p_reader = ctypes.c_void_p()
                    hr_r = _MFREADWRITE.MFCreateSourceReaderFromMediaSource(
                        p_source, p_reader_attr, ctypes.byref(p_reader)
                    )
                    if hr_r != 0 or not p_reader.value:
                        errors.append(format_mf_error(hr_r, f"创建读取器 [{cand.index}] {cand.name}"))
                        try:
                            _vfn(p_source, _VT_SOURCE_SHUTDOWN, ctypes.c_long)(p_source)
                        except Exception:
                            pass
                        _com_release(p_source)
                        continue
                    try:
                        w, h, stride = _configure_reader_rgb32(
                            p_reader, preferred_size=self.preferred_size, is_file_source=False
                        )
                    except Exception as exc:
                        errors.append(f"[{cand.index}] {cand.name}: {exc}")
                        _com_release(p_reader)
                        try:
                            _vfn(p_source, _VT_SOURCE_SHUTDOWN, ctypes.c_long)(p_source)
                        except Exception:
                            pass
                        _com_release(p_source)
                        continue
                    self.device_name = cand.name
                    return p_source, p_reader, w, h, stride, False
                raise RuntimeError("；".join(errors) if errors else "没有可用的摄像头设备。")
            finally:
                for ptr in activates:
                    _com_release(ptr)
        finally:
            _com_release(p_reader_attr)

    def _pump_win32_mf(self) -> None:
        hr_co = _OLE32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        did_co_init = hr_co in (0, 1)
        hr_mf = _MFPLAT.MFStartup(_MF_VERSION, _MFSTARTUP_FULL)
        if hr_mf != 0:
            if did_co_init:
                _OLE32.CoUninitialize()
            raise RuntimeError(format_mf_error(hr_mf, "初始化 Media Foundation"))

        p_source: ctypes.c_void_p | None = None
        p_reader: ctypes.c_void_p | None = None
        try:
            p_source, p_reader, width, height, default_stride, is_file = self._open_mf_session()
            actual_idx = wintypes.DWORD(0)
            flags = wintypes.DWORD(0)
            ts = ctypes.c_int64(0)
            while not self._stop_event.is_set():
                p_sample = ctypes.c_void_p()
                hr = _vfn(
                    p_reader,
                    _VT_READER_READ_SAMPLE,
                    ctypes.c_long,
                    wintypes.DWORD,
                    wintypes.DWORD,
                    ctypes.POINTER(wintypes.DWORD),
                    ctypes.POINTER(wintypes.DWORD),
                    ctypes.POINTER(ctypes.c_int64),
                    ctypes.POINTER(ctypes.c_void_p),
                )(
                    p_reader,
                    _MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    ctypes.byref(actual_idx),
                    ctypes.byref(flags),
                    ctypes.byref(ts),
                    ctypes.byref(p_sample),
                )
                if hr != 0:
                    raise RuntimeError(format_mf_error(hr, "读取摄像头视频帧"))
                fl = int(flags.value)
                if fl & _MF_SOURCE_READERF_ERROR:
                    raise RuntimeError("摄像头视频流报告硬件错误。")
                if fl & _MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED:
                    p_cur = ctypes.c_void_p()
                    if _vfn(
                        p_reader,
                        _VT_READER_GET_CURRENT_MT,
                        ctypes.c_long,
                        wintypes.DWORD,
                        ctypes.POINTER(ctypes.c_void_p),
                    )(p_reader, _MF_SOURCE_READER_FIRST_VIDEO_STREAM, ctypes.byref(p_cur)) == 0 and p_cur.value:
                        try:
                            width, height, default_stride = _read_media_type_geometry(p_cur)
                        finally:
                            _com_release(p_cur)
                if p_sample.value:
                    try:
                        bgra = _read_sample_bgra(p_sample, width, height, default_stride)
                        self._publish_frame(width, height, bgra)
                        if not self._ready_event.is_set():
                            self._ready_event.set()
                    finally:
                        _com_release(p_sample)
                    if is_file:
                        time.sleep(0.033)
                elif fl & _MF_SOURCE_READERF_ENDOFSTREAM:
                    if is_file:
                        pv = _PROPVARIANT_I8(vt=_VT_I8, hVal=0)
                        _vfn(
                            p_reader,
                            _VT_READER_SET_CURRENT_POS,
                            ctypes.c_long,
                            ctypes.POINTER(_GUID),
                            ctypes.POINTER(_PROPVARIANT_I8),
                        )(p_reader, ctypes.byref(_GUID_NULL), ctypes.byref(pv))
                        time.sleep(0.01)
                    else:
                        raise RuntimeError("摄像头视频流已断开。")
                else:
                    time.sleep(0.005)
        finally:
            _com_release(p_reader)
            if p_source is not None and p_source.value:
                try:
                    _vfn(p_source, _VT_SOURCE_SHUTDOWN, ctypes.c_long)(p_source)
                except Exception:
                    pass
                _com_release(p_source)
            try:
                _MFPLAT.MFShutdown()
            except Exception:
                pass
            if did_co_init:
                try:
                    _OLE32.CoUninitialize()
                except Exception:
                    pass


class SyntheticCameraMonitor:
    """Offline deterministic single-channel camera monitor double for tests and HUD verification."""

    is_camera_monitor: bool = True

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        bg_rgb: tuple[int, int, int] = (22, 28, 38),
        overview_size: tuple[int, int] = (640, 360),
        fovea_size: int = 420,
        grid_shape: tuple[int, int] = (4, 3),
        cards: list[CanvasCard] | None = None,
        device_name: str = "Synthetic Camera",
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.overview_size = (max(1, int(overview_size[0])), max(1, int(overview_size[1])))
        self.fovea_size = max(1, int(fovea_size))
        self.grid_shape = (max(1, int(grid_shape[0])), max(1, int(grid_shape[1])))
        self.device_name = str(device_name or "Synthetic Camera")
        self._canvas = SyntheticDesktopCanvas(
            width=self.width,
            height=self.height,
            bg_rgb=bg_rgb,
            overview_size=self.overview_size,
            fovea_size=self.fovea_size,
            grid_shape=self.grid_shape,
            cards=cards,
        )
        self._lock = threading.Lock()
        self._latest: CameraFrameSnapshot | None = None
        self._seq: int = 0
        self.started: bool = False
        self.closed: bool = False
        self.frame_size: tuple[int, int] = (self.width, self.height)
        self._sync_snapshot_from_rgb(self.width, self.height, self._canvas.render_rgb())

    def _sync_snapshot_from_rgb(self, width: int, height: int, rgb_bytes: bytes) -> None:
        bgra = bytearray(width * height * 4)
        bgra[0::4] = rgb_bytes[2::3]
        bgra[1::4] = rgb_bytes[1::3]
        bgra[2::4] = rgb_bytes[0::3]
        bgra[3::4] = b"\xff" * (width * height)
        with self._lock:
            self._seq += 1
            self._latest = CameraFrameSnapshot(
                width=width,
                height=height,
                bgra_bytes=bytes(bgra),
                seq=self._seq,
                timestamp_s=time.perf_counter(),
            )
            self.frame_size = (width, height)

    def start(self) -> None:
        self.started = True
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def set_cards(self, cards: list[CanvasCard]) -> None:
        self._canvas.set_cards(cards)
        self._sync_snapshot_from_rgb(self._canvas.width, self._canvas.height, self._canvas.render_rgb())

    def push_rgb_frame(self, width: int, height: int, rgb_bytes: bytes) -> None:
        w, h = max(1, int(width)), max(1, int(height))
        if len(rgb_bytes) != w * h * 3:
            raise ValueError(f"Expected {w * h * 3} RGB bytes, got {len(rgb_bytes)}")
        self.width = w
        self.height = h
        self._canvas.width = w
        self._canvas.height = h
        self._canvas._rgb_cache = bytes(rgb_bytes)
        self._sync_snapshot_from_rgb(w, h, self._canvas._rgb_cache)

    def effective_overview_size(self, width: int, height: int) -> tuple[int, int]:
        ov, _ = resolve_dual_res_geometry(
            width, height, self.overview_size, self.fovea_size, adaptive=True
        )
        return ov

    def effective_fovea_size(self, width: int, height: int) -> int:
        _, fv = resolve_dual_res_geometry(
            width, height, self.overview_size, self.fovea_size, adaptive=True
        )
        return fv

    def latest_frame(self) -> CameraFrameSnapshot | None:
        with self._lock:
            return self._latest

    def sample_grid_luma(self) -> list[float]:
        snap = self.latest_frame()
        if snap is None:
            return self._canvas.sample_grid_luma()
        cols, rows = self.grid_shape
        return _compute_grid_luma_bgra(snap.bgra_bytes, snap.width, snap.height, cols, rows)

    def capture(
        self,
        gaze_xy: tuple[float, float],
        *,
        include_grid_patches: bool = False,
    ) -> DualResFrame:
        snap = self.latest_frame()
        if snap is not None:
            w, h = snap.width, snap.height
            rgb_bytes = _bgra_to_rgb_bytes(snap.bgra_bytes, w, h)
        else:
            w, h = self.width, self.height
            rgb_bytes = self._canvas.render_rgb()
        ov_size, fv_size = resolve_dual_res_geometry(
            w, h, self.overview_size, self.fovea_size, adaptive=True
        )
        return _build_dual_res_from_rgb(
            rgb_bytes,
            w,
            h,
            gaze_xy,
            overview_size=ov_size,
            fovea_size=fv_size,
            grid_shape=self.grid_shape,
            include_grid_patches=include_grid_patches,
        )
