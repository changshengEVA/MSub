"""Standalone desktop chat window for MSub."""
from msub.chat.app import (
    BackgroundChatRuntime,
    load_chat_html,
    resolve_chat_backend,
    run_desktop_chat,
)
from msub.chat.bridge import (
    DEFAULT_CHAT_CHANNEL,
    DEFAULT_CHAT_CHANNEL_DESC,
    DesktopChatBridge,
    project_trace_for_chat,
)
from msub.chat.overlay_win32 import Win32OverlayController, point_in_normalized_zones
from msub.chat.whisper_win32 import EdgeWhisperHUD, run_edge_whisper_hud

__all__ = [
    "BackgroundChatRuntime",
    "DEFAULT_CHAT_CHANNEL",
    "DEFAULT_CHAT_CHANNEL_DESC",
    "DesktopChatBridge",
    "EdgeWhisperHUD",
    "Win32OverlayController",
    "load_chat_html",
    "point_in_normalized_zones",
    "project_trace_for_chat",
    "resolve_chat_backend",
    "run_desktop_chat",
    "run_edge_whisper_hud",
]
