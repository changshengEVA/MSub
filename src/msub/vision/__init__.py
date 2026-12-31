"""Desktop & single-channel camera monitor visual capture, closed-form oculomotor plant, and dual-color Win32 HUDs."""
from msub.vision.camera import (
    CameraDeviceInfo,
    CameraFrameSnapshot,
    SyntheticCameraMonitor,
    Win32CameraCapturer,
    extract_topdown_bgra_from_strided,
    format_mf_error,
    list_camera_devices,
    select_camera_candidates,
)
from msub.vision.capture import (
    CanvasCard,
    DualResFrame,
    SyntheticDesktopCanvas,
    Win32ScreenCapturer,
    encode_rgb_png,
    resolve_dual_res_geometry,
)
from msub.vision.hud_win32 import CameraMonitorHUD, DesktopVisionHUD
from msub.vision.oculomotor import GridSaliencyDetector, OculomotorPlant, parse_gaze_coords
from msub.vision.runtime import (
    DesktopVisionController,
    build_vision_controller,
    normalize_vision_source,
)

__all__ = [
    "CameraDeviceInfo",
    "CameraFrameSnapshot",
    "CameraMonitorHUD",
    "CanvasCard",
    "DesktopVisionController",
    "DesktopVisionHUD",
    "DualResFrame",
    "GridSaliencyDetector",
    "OculomotorPlant",
    "SyntheticCameraMonitor",
    "SyntheticDesktopCanvas",
    "Win32CameraCapturer",
    "Win32ScreenCapturer",
    "build_vision_controller",
    "encode_rgb_png",
    "extract_topdown_bgra_from_strided",
    "format_mf_error",
    "list_camera_devices",
    "normalize_vision_source",
    "parse_gaze_coords",
    "resolve_dual_res_geometry",
    "select_camera_candidates",
]
