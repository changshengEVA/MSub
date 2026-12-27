"""Local configuration loader for optional LLM, Embedding, and Gmail endpoints."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DEFAULT_GOOGLE_AUTH_URI = "https://accounts.google.com/o/oauth2/v2/auth"
_DEFAULT_GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"


def read_env(path: str | Path) -> dict[str, str]:
    """Read literal KEY=VALUE assignments from a .env file (no interpolation/eval)."""
    values: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        text = stream.read(1024 * 1024 + 1)
    if len(text) > 1024 * 1024:
        raise ValueError("Configuration exceeds the 1 MiB limit")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        key = key.strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            values[key] = value
    return values


@dataclass(frozen=True)
class Endpoint:
    """Validated OpenAI-compatible API endpoint (HTTPS, or HTTP for localhost only)."""

    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout: float = 90.0

    def __post_init__(self) -> None:
        try:
            if not isinstance(self.base_url, str) or any(ord(ch) <= 32 for ch in self.base_url):
                raise ValueError()
            url = urlsplit(self.base_url)
            port = url.port
            scheme_ok = url.scheme == "https" or (
                url.scheme == "http" and (url.hostname or "").lower() in _LOCAL_HOSTS
            )
            if (
                not scheme_ok
                or not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
                or (port is not None and not 1 <= port <= 65535)
            ):
                raise ValueError()
        except (TypeError, ValueError):
            raise ValueError(
                "API endpoint must be HTTPS (or HTTP localhost/127.0.0.1) without credentials, query or fragment"
            ) from None

        if (
            not isinstance(self.api_key, str)
            or not self.api_key
            or not isinstance(self.model, str)
            or not self.model.strip()
        ):
            raise ValueError("API key and model must be configured")
        if (
            len(self.api_key) > 4096
            or any(ord(ch) <= 32 or ord(ch) > 126 for ch in self.api_key)
            or len(self.model) > 128
            or any(ord(ch) < 32 for ch in self.model)
        ):
            raise ValueError("API key or model contains invalid characters or exceeds length limit")
        if (
            type(self.timeout) not in (int, float)
            or not math.isfinite(self.timeout)
            or not 0 < self.timeout <= 600
        ):
            raise ValueError("API timeout must be a finite number in (0, 600] seconds")


def load_gmail_client_json(path: str | Path) -> tuple[str, str, str, str]:
    """Load (client_id, client_secret, auth_uri, token_uri) from a Google OAuth client JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Gmail client JSON must be an object")
    section = raw.get("installed") or raw.get("web") or raw
    if not isinstance(section, dict):
        raise ValueError("Gmail client JSON missing 'installed' or 'web' section")
    client_id = str(section.get("client_id") or "").strip()
    client_secret = str(section.get("client_secret") or "").strip()
    auth_uri = str(section.get("auth_uri") or _DEFAULT_GOOGLE_AUTH_URI).strip()
    token_uri = str(section.get("token_uri") or _DEFAULT_GOOGLE_TOKEN_URI).strip()
    if not client_id or not client_secret:
        raise ValueError("Gmail client JSON missing client_id or client_secret")
    return client_id, client_secret, auth_uri, token_uri


@dataclass(frozen=True)
class GmailConfig:
    """Optional Gmail readonly OAuth2 desktop client configuration."""

    client_id: str
    client_secret: str = field(repr=False)
    auth_uri: str = _DEFAULT_GOOGLE_AUTH_URI
    token_uri: str = _DEFAULT_GOOGLE_TOKEN_URI
    proxy_url: str | None = None
    token_path: Path | None = None
    auth_timeout: float = 120.0

    def __post_init__(self) -> None:
        if not isinstance(self.client_id, str) or not self.client_id.strip():
            raise ValueError("Gmail client_id must be non-empty")
        if not isinstance(self.client_secret, str) or not self.client_secret.strip():
            raise ValueError("Gmail client_secret must be non-empty")
        for label, uri in (("auth_uri", self.auth_uri), ("token_uri", self.token_uri)):
            parsed = urlsplit(uri)
            if parsed.scheme != "https" or not parsed.hostname:
                raise ValueError(f"Gmail {label} must be an HTTPS URL")
        if (
            type(self.auth_timeout) not in (int, float)
            or not math.isfinite(self.auth_timeout)
            or not 1.0 <= self.auth_timeout <= 600.0
        ):
            raise ValueError("Gmail auth_timeout must be in [1, 600] seconds")


def _split_id_list(raw: str) -> tuple[str, ...]:
    items: list[str] = []
    for tok in re.split(r"[\s,，]+", str(raw or "").strip()):
        clean = tok.strip()
        if clean and clean not in items:
            items.append(clean)
    return tuple(items)


def load_env_values(
    path: str | Path = ".env",
    *,
    profile_dir: str | Path | None = None,
) -> dict[str, str]:
    """Load config with precedence: os.environ > profile_dir/.env > base path (.env).

    Blank placeholder entries in higher layers never wipe out non-empty base values.
    """
    base_path = Path(path)
    values: dict[str, str] = read_env(base_path) if base_path.is_file() else {}

    if profile_dir is not None:
        prof_env = Path(profile_dir) / ".env"
        same_file = base_path.is_file() and prof_env.is_file() and prof_env.resolve() == base_path.resolve()
        if prof_env.is_file() and not same_file:
            for k, v in read_env(prof_env).items():
                if v != "" or k not in values:
                    values[k] = v

    for k, v in os.environ.items():
        if k.startswith("M_AGENT_"):
            if v != "" or k not in values:
                values[k] = v
    return values


@dataclass(frozen=True)
class QQShellConfig:
    """OneBot v11 (NapCatQQ / Lagrange / LLOneBot) peripheral shell settings."""

    ws_url: str = "ws://127.0.0.1:3001"
    token: str = field(default="", repr=False)
    primary_user: str = ""
    allowed_users: tuple[str, ...] = ()
    allowed_groups: tuple[str, ...] = ()
    gateway_url: str = "ws://127.0.0.1:8765/ws/shell"
    channel: str = "im_qq"

    @classmethod
    def from_values(cls, values: Mapping[str, str]) -> QQShellConfig:
        ws_url = values.get("M_AGENT_QQ_WS_URL", "").strip() or "ws://127.0.0.1:3001"
        token = values.get("M_AGENT_QQ_TOKEN", "").strip()
        primary = values.get("M_AGENT_QQ_PRIMARY_USER", "").strip()
        users_list = list(_split_id_list(values.get("M_AGENT_QQ_ALLOWED_USERS", "")))
        if primary and primary not in users_list:
            users_list.insert(0, primary)
        groups = _split_id_list(values.get("M_AGENT_QQ_ALLOWED_GROUPS", ""))
        gw_url = values.get("M_AGENT_QQ_GATEWAY_URL", "").strip() or "ws://127.0.0.1:8765/ws/shell"
        channel = values.get("M_AGENT_QQ_CHANNEL", "").strip().lower() or "im_qq"
        return cls(
            ws_url=ws_url,
            token=token,
            primary_user=primary,
            allowed_users=tuple(users_list),
            allowed_groups=groups,
            gateway_url=gw_url,
            channel=channel,
        )


@dataclass(frozen=True)
class LabConfig:
    """Optional real-model, Gmail, and shell configuration; missing entries degrade cleanly."""

    llm: Endpoint | None = None
    embedding: Endpoint | None = None
    embedding_dimensions: int = 1024
    gmail: GmailConfig | None = None
    gmail_credentials_path: str | None = None
    gmail_proxy: str | None = None
    gmail_token_path: str | None = None
    qq: QQShellConfig = field(default_factory=QQShellConfig)

    def __post_init__(self) -> None:
        if type(self.embedding_dimensions) is not int or not 1 <= self.embedding_dimensions <= 4096:
            raise ValueError("Embedding dimensions must be an integer in 1..4096")

    @classmethod
    def load(
        cls,
        path: str | Path = ".env",
        *,
        profile_dir: str | Path | None = None,
    ) -> LabConfig:
        values = load_env_values(path, profile_dir=profile_dir)

        def _optional_endpoint(prefix: str, default_timeout: float) -> Endpoint | None:
            base_url = values.get(prefix + "_BASE_URL", "").strip()
            model = values.get(prefix + "_MODEL", "").strip()
            api_key = values.get(prefix + "_API_KEY", "").strip()
            if not base_url or not model or not api_key:
                return None
            raw_timeout = values.get(prefix + "_TIMEOUT", "").strip()
            try:
                timeout = float(raw_timeout) if raw_timeout else default_timeout
            except ValueError:
                timeout = default_timeout
            return Endpoint(base_url=base_url, model=model, api_key=api_key, timeout=timeout)

        raw_dim = values.get("M_AGENT_EMBED_DIMENSIONS", "").strip()
        try:
            dimensions = int(raw_dim) if raw_dim else 1024
        except ValueError:
            dimensions = 1024
        dimensions = max(1, min(4096, dimensions))

        gmail_proxy = values.get("M_AGENT_GMAIL_PROXY", "").strip() or None
        gmail_creds_path = values.get("M_AGENT_GMAIL_CREDENTIALS", "").strip() or None
        gmail_token_path = values.get("M_AGENT_GMAIL_TOKEN_PATH", "").strip() or None
        raw_gmail_timeout = values.get("M_AGENT_GMAIL_AUTH_TIMEOUT", "").strip()
        try:
            gmail_timeout = float(raw_gmail_timeout) if raw_gmail_timeout else 120.0
        except ValueError:
            gmail_timeout = 120.0
        gmail_timeout = max(1.0, min(600.0, gmail_timeout))

        gmail_cfg: GmailConfig | None = None
        g_cid = values.get("M_AGENT_GMAIL_CLIENT_ID", "").strip()
        g_sec = values.get("M_AGENT_GMAIL_CLIENT_SECRET", "").strip()
        tok_path_obj = Path(gmail_token_path) if gmail_token_path else None
        if g_cid and g_sec:
            gmail_cfg = GmailConfig(
                client_id=g_cid,
                client_secret=g_sec,
                proxy_url=gmail_proxy,
                token_path=tok_path_obj,
                auth_timeout=gmail_timeout,
            )
        elif gmail_creds_path and Path(gmail_creds_path).is_file():
            cid, sec, auth_uri, token_uri = load_gmail_client_json(gmail_creds_path)
            gmail_cfg = GmailConfig(
                client_id=cid,
                client_secret=sec,
                auth_uri=auth_uri,
                token_uri=token_uri,
                proxy_url=gmail_proxy,
                token_path=tok_path_obj,
                auth_timeout=gmail_timeout,
            )

        return cls(
            llm=_optional_endpoint("M_AGENT_LLM", 90.0),
            embedding=_optional_endpoint("M_AGENT_EMBED", 60.0),
            embedding_dimensions=dimensions,
            gmail=gmail_cfg,
            gmail_credentials_path=gmail_creds_path,
            gmail_proxy=gmail_proxy,
            gmail_token_path=gmail_token_path,
            qq=QQShellConfig.from_values(values),
        )

    def public(self) -> dict[str, object]:
        return {
            "llm": {"model": self.llm.model, "base_url": self.llm.base_url} if self.llm else None,
            "embedding": (
                {
                    "model": self.embedding.model,
                    "base_url": self.embedding.base_url,
                    "dimensions": self.embedding_dimensions,
                }
                if self.embedding
                else None
            ),
            "gmail": {"configured": self.gmail is not None},
            "qq": {
                "ws_url": self.qq.ws_url,
                "primary_user": self.qq.primary_user,
                "allowed_users_count": len(self.qq.allowed_users),
                "allowed_groups_count": len(self.qq.allowed_groups),
                "channel": self.qq.channel,
            },
        }
