"""Local configuration loader for optional LLM, VLM, Embedding, and Gmail endpoints."""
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
_CFG_PREFIXES = ("MSUB_", "M_AGENT_")


def _cfg_val(values: Mapping[str, str], suffix: str, default: str = "") -> str:
    for pfx in _CFG_PREFIXES:
        raw = values.get(pfx + suffix, "").strip()
        if raw:
            return raw
    return default


def _merge_env_layer(
    target: dict[str, str],
    layer: Mapping[str, str],
    *,
    filter_known_prefixes: bool = False,
) -> None:
    # Apply legacy M_AGENT_* first, then MSUB_* so MSUB_* wins within the same layer,
    # while non-empty values in higher layers override lower layers regardless of prefix.
    ordered: list[tuple[str, str]] = []
    for pass_kind in ("other", "legacy", "primary"):
        for k, v in layer.items():
            is_primary = k.startswith("MSUB_")
            is_legacy = k.startswith("M_AGENT_")
            if filter_known_prefixes and not (is_primary or is_legacy):
                continue
            if (
                (pass_kind == "primary" and is_primary)
                or (pass_kind == "legacy" and is_legacy)
                or (pass_kind == "other" and not is_primary and not is_legacy)
            ):
                ordered.append((k, v))
    for k, v in ordered:
        if v != "" or k not in target:
            target[k] = v
        if k.startswith("MSUB_"):
            canon = k
        elif k.startswith("M_AGENT_"):
            canon = "MSUB_" + k[len("M_AGENT_") :]
        else:
            continue
        if v != "" or canon not in target:
            target[canon] = v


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


def _parse_bool(raw: str, default: bool) -> bool:
    val = str(raw or "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def _resolve_http_proxy(values: Mapping[str, str], specific_suffix: str) -> str | None:
    return (
        _cfg_val(values, specific_suffix)
        or _cfg_val(values, "WEB_PROXY")
        or _cfg_val(values, "HTTP_PROXY")
        or _cfg_val(values, "GMAIL_PROXY")
        or None
    )


def load_env_values(
    path: str | Path = ".env",
    *,
    profile_dir: str | Path | None = None,
) -> dict[str, str]:
    """Load config with precedence: os.environ > profile_dir/.env > base path (.env).

    Blank placeholder entries in higher layers never wipe out non-empty base values.
    """
    base_path = Path(path)
    values: dict[str, str] = {}
    if base_path.is_file():
        _merge_env_layer(values, read_env(base_path))

    if profile_dir is not None:
        prof_env = Path(profile_dir) / ".env"
        same_file = base_path.is_file() and prof_env.is_file() and prof_env.resolve() == base_path.resolve()
        if prof_env.is_file() and not same_file:
            _merge_env_layer(values, read_env(prof_env))

    _merge_env_layer(values, os.environ, filter_known_prefixes=True)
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
        ws_url = _cfg_val(values, "QQ_WS_URL") or "ws://127.0.0.1:3001"
        token = _cfg_val(values, "QQ_TOKEN")
        primary = _cfg_val(values, "QQ_PRIMARY_USER")
        users_list = list(_split_id_list(_cfg_val(values, "QQ_ALLOWED_USERS")))
        if primary and primary not in users_list:
            users_list.insert(0, primary)
        groups = _split_id_list(_cfg_val(values, "QQ_ALLOWED_GROUPS"))
        gw_url = _cfg_val(values, "QQ_GATEWAY_URL") or "ws://127.0.0.1:8765/ws/shell"
        channel = _cfg_val(values, "QQ_CHANNEL").lower() or "im_qq"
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
class MailShellConfig:
    """Gmail real-time perceptual shell and outbound send-gate configuration."""

    poll_interval_s: float = 25.0
    idle_max_interval_s: float = 120.0
    sensor_id: str = "mail_gmail"
    gateway_url: str = "ws://127.0.0.1:8765/ws/shell"
    vip_senders: tuple[str, ...] = ()
    ignore_promotions: bool = True
    startup_summary: bool = True
    max_individual_burst: int = 3
    max_pulses_per_min: int = 3
    allow_send: bool = False

    @classmethod
    def from_values(cls, values: Mapping[str, str]) -> MailShellConfig:
        raw_poll = _cfg_val(values, "MAIL_POLL_INTERVAL")
        try:
            poll_s = float(raw_poll) if raw_poll else 25.0
        except ValueError:
            poll_s = 25.0
        poll_s = max(5.0, min(3600.0, poll_s))

        raw_max_poll = _cfg_val(values, "MAIL_MAX_POLL_INTERVAL")
        try:
            idle_max_s = float(raw_max_poll) if raw_max_poll else max(120.0, poll_s)
        except ValueError:
            idle_max_s = max(120.0, poll_s)
        idle_max_s = max(poll_s, min(3600.0, idle_max_s))

        sensor_id = _cfg_val(values, "MAIL_SENSOR_ID").lower() or "mail_gmail"
        gw_url = _cfg_val(values, "MAIL_GATEWAY_URL") or "ws://127.0.0.1:8765/ws/shell"
        vip_senders = tuple(s.lower() for s in _split_id_list(_cfg_val(values, "MAIL_VIP_SENDERS")))
        ignore_promotions = _parse_bool(_cfg_val(values, "MAIL_IGNORE_PROMOTIONS"), True)
        startup_summary = _parse_bool(_cfg_val(values, "MAIL_STARTUP_SUMMARY"), True)

        raw_burst = _cfg_val(values, "MAIL_MAX_BURST")
        try:
            max_burst = int(raw_burst) if raw_burst else 3
        except ValueError:
            max_burst = 3
        max_burst = max(1, min(10, max_burst))

        raw_ppm = _cfg_val(values, "MAIL_MAX_PULSES_PER_MIN")
        try:
            max_ppm = int(raw_ppm) if raw_ppm else 3
        except ValueError:
            max_ppm = 3
        max_ppm = max(1, min(30, max_ppm))

        raw_allow_send = _cfg_val(values, "GMAIL_ALLOW_SEND") or _cfg_val(values, "MAIL_ALLOW_SEND")
        allow_send = _parse_bool(raw_allow_send, False)

        return cls(
            poll_interval_s=poll_s,
            idle_max_interval_s=idle_max_s,
            sensor_id=sensor_id,
            gateway_url=gw_url,
            vip_senders=vip_senders,
            ignore_promotions=ignore_promotions,
            startup_summary=startup_summary,
            max_individual_burst=max_burst,
            max_pulses_per_min=max_ppm,
            allow_send=allow_send,
        )


@dataclass(frozen=True)
class WebToolsConfig:
    """Web search and safe HTML fetch tool configuration."""

    provider: str = "auto"
    tavily_api_key: str = field(default="", repr=False)
    brave_api_key: str = field(default="", repr=False)
    searxng_url: str = ""
    proxy_url: str | None = None
    timeout: float = 20.0
    max_results: int = 6
    max_fetch_chars: int = 4000

    @classmethod
    def from_values(cls, values: Mapping[str, str]) -> WebToolsConfig:
        raw_provider = _cfg_val(values, "WEB_SEARCH_PROVIDER").lower() or "auto"
        provider = raw_provider if raw_provider in ("auto", "tavily", "brave", "searxng", "ddg") else "auto"

        raw_timeout = _cfg_val(values, "WEB_TIMEOUT")
        try:
            timeout = float(raw_timeout) if raw_timeout else 20.0
        except ValueError:
            timeout = 20.0
        timeout = max(2.0, min(120.0, timeout))

        raw_max_res = _cfg_val(values, "WEB_MAX_RESULTS")
        try:
            max_results = int(raw_max_res) if raw_max_res else 6
        except ValueError:
            max_results = 6
        max_results = max(1, min(15, max_results))

        raw_fetch_chars = _cfg_val(values, "WEB_MAX_FETCH_CHARS")
        try:
            max_fetch_chars = int(raw_fetch_chars) if raw_fetch_chars else 4000
        except ValueError:
            max_fetch_chars = 4000
        max_fetch_chars = max(500, min(20000, max_fetch_chars))

        return cls(
            provider=provider,
            tavily_api_key=_cfg_val(values, "TAVILY_API_KEY"),
            brave_api_key=_cfg_val(values, "BRAVE_API_KEY"),
            searxng_url=_cfg_val(values, "SEARXNG_URL").rstrip("/"),
            proxy_url=_resolve_http_proxy(values, "WEB_PROXY"),
            timeout=timeout,
            max_results=max_results,
            max_fetch_chars=max_fetch_chars,
        )


@dataclass(frozen=True)
class CalendarConfig:
    """Local AGENDA/JSON calendar and optional Google Calendar backend settings."""

    backend: str = "local"
    gcal_calendar_id: str = "primary"
    proxy_url: str | None = None
    default_days: int = 7

    @classmethod
    def from_values(cls, values: Mapping[str, str]) -> CalendarConfig:
        raw_backend = _cfg_val(values, "CALENDAR_BACKEND").lower() or "local"
        backend = raw_backend if raw_backend in ("local", "gcal") else "local"
        cal_id = _cfg_val(values, "GCAL_CALENDAR_ID") or "primary"
        raw_days = _cfg_val(values, "CALENDAR_DEFAULT_DAYS")
        try:
            default_days = int(raw_days) if raw_days else 7
        except ValueError:
            default_days = 7
        default_days = max(1, min(90, default_days))
        return cls(
            backend=backend,
            gcal_calendar_id=cal_id,
            proxy_url=_resolve_http_proxy(values, "CALENDAR_PROXY"),
            default_days=default_days,
        )


@dataclass(frozen=True)
class WeatherConfig:
    """Key-less Open-Meteo weather query settings."""

    default_city: str = ""
    proxy_url: str | None = None
    timeout: float = 15.0

    @classmethod
    def from_values(cls, values: Mapping[str, str]) -> WeatherConfig:
        raw_timeout = _cfg_val(values, "WEATHER_TIMEOUT")
        try:
            timeout = float(raw_timeout) if raw_timeout else 15.0
        except ValueError:
            timeout = 15.0
        timeout = max(2.0, min(60.0, timeout))
        return cls(
            default_city=_cfg_val(values, "WEATHER_DEFAULT_CITY"),
            proxy_url=_resolve_http_proxy(values, "WEATHER_PROXY"),
            timeout=timeout,
        )


@dataclass(frozen=True)
class VisionConfig:
    """Single active visual screen configuration ('screen' desktop or 'camera' monitor)."""

    source: str = "screen"
    camera_device: str = ""

    @classmethod
    def from_values(cls, values: Mapping[str, str]) -> VisionConfig:
        raw_src = _cfg_val(values, "VISION_SOURCE").lower()
        if raw_src in ("camera", "monitor", "webcam"):
            source = "camera"
        else:
            source = "screen"
        return cls(
            source=source,
            camera_device=_cfg_val(values, "VISION_CAMERA"),
        )


@dataclass(frozen=True)
class LabConfig:
    """Optional real-model, Gmail, and shell configuration; missing entries degrade cleanly."""

    llm: Endpoint | None = None
    vlm: Endpoint | None = None
    embedding: Endpoint | None = None
    embedding_dimensions: int = 1024
    gmail: GmailConfig | None = None
    gmail_credentials_path: str | None = None
    gmail_proxy: str | None = None
    gmail_token_path: str | None = None
    qq: QQShellConfig = field(default_factory=QQShellConfig)
    mail: MailShellConfig = field(default_factory=MailShellConfig)
    web: WebToolsConfig = field(default_factory=WebToolsConfig)
    calendar: CalendarConfig = field(default_factory=CalendarConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)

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

        def _optional_endpoint(kind: str, default_timeout: float) -> Endpoint | None:
            base_url = _cfg_val(values, f"{kind}_BASE_URL")
            model = _cfg_val(values, f"{kind}_MODEL")
            api_key = _cfg_val(values, f"{kind}_API_KEY")
            if not base_url or not model or not api_key:
                return None
            raw_timeout = _cfg_val(values, f"{kind}_TIMEOUT")
            try:
                timeout = float(raw_timeout) if raw_timeout else default_timeout
            except ValueError:
                timeout = default_timeout
            return Endpoint(base_url=base_url, model=model, api_key=api_key, timeout=timeout)

        raw_dim = _cfg_val(values, "EMBED_DIMENSIONS")
        try:
            dimensions = int(raw_dim) if raw_dim else 1024
        except ValueError:
            dimensions = 1024
        dimensions = max(1, min(4096, dimensions))

        gmail_proxy = (
            _cfg_val(values, "GMAIL_PROXY")
            or _cfg_val(values, "HTTP_PROXY")
            or _cfg_val(values, "WEB_PROXY")
            or None
        )
        gmail_creds_path = _cfg_val(values, "GMAIL_CREDENTIALS") or None
        gmail_token_path = _cfg_val(values, "GMAIL_TOKEN_PATH") or None
        raw_gmail_timeout = _cfg_val(values, "GMAIL_AUTH_TIMEOUT")
        try:
            gmail_timeout = float(raw_gmail_timeout) if raw_gmail_timeout else 120.0
        except ValueError:
            gmail_timeout = 120.0
        gmail_timeout = max(1.0, min(600.0, gmail_timeout))

        gmail_cfg: GmailConfig | None = None
        g_cid = _cfg_val(values, "GMAIL_CLIENT_ID")
        g_sec = _cfg_val(values, "GMAIL_CLIENT_SECRET")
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
            llm=_optional_endpoint("LLM", 90.0),
            vlm=_optional_endpoint("VLM", 90.0),
            embedding=_optional_endpoint("EMBED", 60.0),
            embedding_dimensions=dimensions,
            gmail=gmail_cfg,
            gmail_credentials_path=gmail_creds_path,
            gmail_proxy=gmail_proxy,
            gmail_token_path=gmail_token_path,
            qq=QQShellConfig.from_values(values),
            mail=MailShellConfig.from_values(values),
            web=WebToolsConfig.from_values(values),
            calendar=CalendarConfig.from_values(values),
            weather=WeatherConfig.from_values(values),
            vision=VisionConfig.from_values(values),
        )

    def public(self) -> dict[str, object]:
        return {
            "llm": {"model": self.llm.model, "base_url": self.llm.base_url} if self.llm else None,
            "vlm": {"model": self.vlm.model, "base_url": self.vlm.base_url} if self.vlm else None,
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
            "mail": {
                "sensor_id": self.mail.sensor_id,
                "poll_interval_s": self.mail.poll_interval_s,
                "ignore_promotions": self.mail.ignore_promotions,
                "allow_send": self.mail.allow_send,
            },
            "web": {
                "provider": self.web.provider,
                "tavily_configured": bool(self.web.tavily_api_key),
                "brave_configured": bool(self.web.brave_api_key),
                "searxng_configured": bool(self.web.searxng_url),
                "max_results": self.web.max_results,
            },
            "calendar": {
                "backend": self.calendar.backend,
                "default_days": self.calendar.default_days,
            },
            "weather": {
                "default_city": self.weather.default_city,
            },
            "vision": {
                "source": self.vision.source,
                "camera_device": self.vision.camera_device,
            },
            "qq": {
                "ws_url": self.qq.ws_url,
                "primary_user": self.qq.primary_user,
                "allowed_users_count": len(self.qq.allowed_users),
                "allowed_groups_count": len(self.qq.allowed_groups),
                "channel": self.qq.channel,
            },
        }
