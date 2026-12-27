"""Zero-dependency Shell Gateway package for multi-shell concurrent attachment."""
from msub.gateway.hub import ShellGateway, validate_channel_id
from msub.gateway.websocket import (
    WebSocketConnection,
    WebSocketError,
    compute_accept_key,
    is_websocket_upgrade,
    ws_connect,
    ws_connect_url,
)

__all__ = [
    "ShellGateway",
    "WebSocketConnection",
    "WebSocketError",
    "compute_accept_key",
    "is_websocket_upgrade",
    "validate_channel_id",
    "ws_connect",
    "ws_connect_url",
]
