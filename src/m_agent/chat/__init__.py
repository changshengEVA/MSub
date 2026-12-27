"""Standalone desktop chat window for M-Agent."""
from m_agent.chat.app import (
    BackgroundChatRuntime,
    load_chat_html,
    resolve_chat_backend,
    run_desktop_chat,
)
from m_agent.chat.bridge import (
    DEFAULT_CHAT_CHANNEL,
    DEFAULT_CHAT_CHANNEL_DESC,
    DesktopChatBridge,
    project_trace_for_chat,
)

__all__ = [
    "BackgroundChatRuntime",
    "DEFAULT_CHAT_CHANNEL",
    "DEFAULT_CHAT_CHANNEL_DESC",
    "DesktopChatBridge",
    "load_chat_html",
    "project_trace_for_chat",
    "resolve_chat_backend",
    "run_desktop_chat",
]
