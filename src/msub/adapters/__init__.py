"""External HTTP model and Gmail adapters (config, JSON client, Embedding, SSE, Gmail OAuth2)."""
from msub.adapters.clock_tool import ClockTool, format_clock_reading
from msub.adapters.config import (
    Endpoint,
    GmailConfig,
    LabConfig,
    QQShellConfig,
    load_env_values,
    load_gmail_client_json,
    read_env,
)
from msub.adapters.embedding import EmbeddingClient
from msub.adapters.gmail import GmailClient, GmailError, GmailOAuthManager, GmailToolSuite
from msub.adapters.http_json import ModelAPIError, post_json
from msub.adapters.llm_stream import OpenAIStreamBackend, parse_sse_line, parse_sse_lines

__all__ = [
    "ClockTool",
    "EmbeddingClient",
    "Endpoint",
    "GmailClient",
    "GmailConfig",
    "GmailError",
    "GmailOAuthManager",
    "GmailToolSuite",
    "LabConfig",
    "ModelAPIError",
    "OpenAIStreamBackend",
    "QQShellConfig",
    "format_clock_reading",
    "load_env_values",
    "load_gmail_client_json",
    "parse_sse_line",
    "parse_sse_lines",
    "post_json",
    "read_env",
]
