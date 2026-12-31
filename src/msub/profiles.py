"""Conda-style profile/environment ('档') storage manager for MSub."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
from typing import Any
from urllib.request import ProxyHandler, build_opener

from msub.adapters.config import read_env

DEFAULT_CHAT_ENV = "main"
DEFAULT_LAB_ENV = "lab"
LEGACY_ENV = "legacy"
PERSONA_FILENAME = "persona.md"
ENV_DOTENV_FILENAME = ".env"
BRAIN_LOCK_FILENAME = ".brain.lock"
BRAIN_INFO_FILENAME = ".brain.json"
MAX_PERSONA_CHARS = 8000

PROFILE_DOTENV_TEMPLATE = """# MSub 档位专属配置（仅对当前档位生效；非空项会覆盖项目根目录 .env，留空则自动继承根目录 .env 或默认行为）

# --- 网络代理（Gmail、联网搜索、网页抓取、日历、天气共用；已开 TUN 全局模式可留空）---
# 例：http://127.0.0.1:7890
MSUB_HTTP_PROXY=

# --- QQ 外设壳配置（OneBot v11 / NapCatQQ 正向 WebSocket）---
# NapCatQQ WebSocket 服务器地址（留空默认 ws://127.0.0.1:3001）
MSUB_QQ_WS_URL=
# OneBot Access Token（若 NapCatQQ 未设置 Token 可留空）
MSUB_QQ_TOKEN=
# 主人个人 QQ 号（必填：既是私聊白名单，也使 im_qq 启动即绑定目标、支持主动/半夜发私聊）
MSUB_QQ_PRIMARY_USER=
# 可选：额外允许私聊交互的 QQ 号（多个用英文逗号分隔）
MSUB_QQ_ALLOWED_USERS=
# 可选：允许旁听与发言的 QQ 群号（多个用英文逗号分隔，不填则不响应群聊）
MSUB_QQ_ALLOWED_GROUPS=

# --- Gmail 邮件实时感知与执行配置 ---
# 可选：覆盖 OAuth client_secret.json 路径（留空默认使用 data/envs/<档名>/gmail/ 或共享 data/gmail/）
MSUB_GMAIL_CREDENTIALS=
# 可选：单独覆盖 Gmail 代理（留空自动继承上方 MSUB_HTTP_PROXY）
MSUB_GMAIL_PROXY=
# 是否允许直接对外发邮件 gmail_send（1=允许，留空默认 0=仅创建草稿待确认）
MSUB_GMAIL_ALLOW_SEND=
# 重要发件人白名单（邮箱或 @域名，多个用英文逗号分隔；来信提权为 u0=0.80 及时提醒）
MSUB_MAIL_VIP_SENDERS=
# 基础轮询间隔秒数（留空默认 25，闲时自适应退避）
MSUB_MAIL_POLL_INTERVAL=
# 闲时最大轮询间隔秒数（留空默认 120）
MSUB_MAIL_MAX_POLL_INTERVAL=
# 是否过滤促销/群发订阅邮件（留空默认 1=过滤，0=不过滤）
MSUB_MAIL_IGNORE_PROMOTIONS=
# 冷启动是否发送 1 条未读态势摘要（留空默认 1=发送，0=关闭）
MSUB_MAIL_STARTUP_SUMMARY=
# 单批直接逐条入脑的邮件上限（留空默认 3，超出折叠为 1 条汇总）
MSUB_MAIL_MAX_BURST=
# 每分钟入脑邮件脉冲上限（留空默认 3）
MSUB_MAIL_MAX_PULSES_PER_MIN=

# --- 联网搜索与网页正文精读配置（留空自动使用零 Key DuckDuckGo / Wikipedia 兜底）---
# 搜索后端：auto / tavily / brave / searxng / ddg（留空默认 auto）
MSUB_WEB_SEARCH_PROVIDER=
# Tavily 搜索 API Key（推荐，tavily.com 免费额度）
MSUB_TAVILY_API_KEY=
# Brave Search API Key
MSUB_BRAVE_API_KEY=
# 自建 SearXNG 实例地址（例：http://127.0.0.1:8080）
MSUB_SEARXNG_URL=
# 可选：单独覆盖联网工具代理（留空自动继承上方 MSUB_HTTP_PROXY）
MSUB_WEB_PROXY=
# 单次搜索返回条数上限（留空默认 6）
MSUB_WEB_MAX_RESULTS=
# 网页精读正文截断字数上限（留空默认 4000）
MSUB_WEB_MAX_FETCH_CHARS=

# --- 日程日历与待办配置 ---
# 后端：local（默认本地 events.json + AGENDA.md）或 gcal（同步 Google Calendar v3）
MSUB_CALENDAR_BACKEND=
# Google Calendar 日历 ID（仅 gcal 模式生效，留空默认 primary）
MSUB_GCAL_CALENDAR_ID=
# calendar_upcoming 默认查询天数（留空默认 7）
MSUB_CALENDAR_DEFAULT_DAYS=

# --- 实时天气与生活时空配置（直连免 Key Open-Meteo）---
# 默认所在城市（例：成都、北京；留空时调用需显式传城市名）
MSUB_WEATHER_DEFAULT_CITY=

# --- 视觉屏幕配置（同一时刻仅挂载一块屏幕）---
# 默认视觉源：screen（电脑桌面）或 camera（单路摄像头监视器屏幕）
MSUB_VISION_SOURCE=
# 摄像头设备编号或名称关键词（留空自动优先选择物理摄像头；也可填本地视频文件路径测试）
MSUB_VISION_CAMERA=

# --- 可选：仅在当前档位覆盖底层模型接口（留空继承根目录 .env）---
# MSUB_LLM_BASE_URL=
# MSUB_LLM_MODEL=
# MSUB_LLM_API_KEY=
# MSUB_VLM_BASE_URL=
# MSUB_VLM_MODEL=
# MSUB_VLM_API_KEY=
# MSUB_EMBED_BASE_URL=
# MSUB_EMBED_MODEL=
# MSUB_EMBED_API_KEY=
"""

_ENV_NAME_RE = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff._-]{0,47}$")
_WIN_RESERVED = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
_LEGACY_SUBDIRS = ("memory", "sessions", "tracks")
_ENV_SUBDIRS = ("memory", "sessions", "tracks")
_CLONE_SUBDIRS = ("memory", "tracks")


def validate_env_name(name: str) -> str:
    """Validate a profile/environment name (supports ASCII & CJK, blocks traversal/reserved)."""
    clean = str(name or "").strip()
    if not clean or clean in {".", ".."}:
        raise ValueError(f"非法的存档环境名：{name!r}")
    if not _ENV_NAME_RE.fullmatch(clean):
        raise ValueError(
            f"非法的存档环境名：{clean!r}（仅允许中英文、数字、点、下划线、连字符，长度 1–48）"
        )
    stem = clean.split(".", 1)[0].lower()
    if stem in _WIN_RESERVED:
        raise ValueError(f"存档环境名不能使用系统保留名：{clean!r}")
    return clean


def _dir_has_content(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(path.iterdir())


def _move_tree_best_effort(src: Path, dst: Path) -> None:
    """Recursively move files from src into dst, falling back to copy on Windows file locks."""
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src, topdown=False):
        root_path = Path(root)
        rel = root_path.relative_to(src)
        target_root = dst / rel
        target_root.mkdir(parents=True, exist_ok=True)
        for fname in files:
            src_file = root_path / fname
            dst_file = target_root / fname
            if dst_file.exists():
                continue
            try:
                os.replace(src_file, dst_file)
            except OSError:
                try:
                    shutil.copy2(src_file, dst_file)
                    try:
                        src_file.unlink()
                    except OSError:
                        pass
                except OSError:
                    pass
        for dname in dirs:
            try:
                (root_path / dname).rmdir()
            except OSError:
                pass
    try:
        src.rmdir()
    except OSError:
        pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _count_memories(env_path: Path) -> int:
    entries = env_path / "memory" / "entries.jsonl"
    if not entries.is_file():
        return 0
    try:
        with entries.open("r", encoding="utf-8") as fh:
            return sum(1 for ln in fh if ln.strip())
    except OSError:
        return 0


def _count_archives(env_path: Path) -> int:
    db_path = env_path / "memory" / "archive.sqlite"
    if not db_path.is_file():
        return 0
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT COUNT(*) FROM archive_entries").fetchone()
        return int(row[0]) if row else 0
    except sqlite3.Error:
        return 0
    finally:
        if conn is not None:
            conn.close()


def _count_sessions(env_path: Path) -> int:
    sdir = env_path / "sessions"
    if not sdir.is_dir():
        return 0
    try:
        return sum(1 for p in sdir.glob("*.jsonl") if p.is_file())
    except OSError:
        return 0


def load_persona_from_dir(data_dir: str | Path, *, fallback_root: str | Path | None = None) -> str:
    """Load optional persona.md from data_dir, falling back to fallback_root/persona.md."""
    local_path = Path(data_dir) / PERSONA_FILENAME
    if local_path.is_file():
        try:
            return local_path.read_text(encoding="utf-8-sig").strip()[:MAX_PERSONA_CHARS]
        except OSError:
            return ""
    if fallback_root is not None:
        fb_path = Path(fallback_root) / PERSONA_FILENAME
        if fb_path.is_file():
            try:
                return fb_path.read_text(encoding="utf-8-sig").strip()[:MAX_PERSONA_CHARS]
            except OSError:
                return ""
    return ""


def _has_persona_file(env_path: Path) -> bool:
    p = env_path / PERSONA_FILENAME
    if not p.is_file():
        return False
    try:
        return bool(p.read_text(encoding="utf-8-sig").strip())
    except OSError:
        return False


def _has_dotenv_overrides(env_path: Path) -> bool:
    p = env_path / ENV_DOTENV_FILENAME
    if not p.is_file():
        return False
    try:
        return any(str(v).strip() != "" for v in read_env(p).values())
    except OSError:
        return False


@dataclass(frozen=True)
class EnvInfo:
    """Metadata and storage counts for a single MSub profile/environment ('档')."""

    name: str
    path: Path
    active: bool
    description: str
    created_at: str
    cloned_from: str | None
    memory_count: int
    archive_count: int
    session_count: int
    has_persona: bool = False
    has_dotenv: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "active": self.active,
            "description": self.description,
            "created_at": self.created_at,
            "cloned_from": self.cloned_from,
            "memory_count": self.memory_count,
            "archive_count": self.archive_count,
            "session_count": self.session_count,
            "has_persona": self.has_persona,
            "has_dotenv": self.has_dotenv,
        }


_IN_PROCESS_LOCKS: set[str] = set()
_IN_PROCESS_GUARD = threading.Lock()


def _lock_key(data_dir: str | Path) -> str:
    return os.path.normcase(str(Path(data_dir).resolve()))


def read_brain_info(data_dir: str | Path) -> dict[str, Any] | None:
    """Safely read .brain.json published by a running brain process for data_dir."""
    info_path = Path(data_dir) / BRAIN_INFO_FILENAME
    if not info_path.is_file():
        return None
    try:
        raw = json.loads(info_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def is_profile_locked_in_process(data_dir: str | Path) -> bool:
    """Return True if this Python process already holds the brain lock for data_dir."""
    key = _lock_key(data_dir)
    with _IN_PROCESS_GUARD:
        return key in _IN_PROCESS_LOCKS


def discover_running_brain(data_dir: str | Path, *, timeout: float = 0.6) -> dict[str, Any] | None:
    """Probe .brain.json endpoint to confirm a live brain serves data_dir right now."""
    info = read_brain_info(data_dir)
    if not info:
        return None
    lab_url = str(info.get("lab_url") or "").strip().rstrip("/")
    if not lab_url:
        return None
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"{lab_url}/api/state", timeout=timeout) as resp:
            state = json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    sid = str(state.get("session_id") or "").strip()
    if not sid:
        return None
    info_sid = str(info.get("session_id") or "").strip()
    info_prof = str(info.get("profile_name") or "").strip()
    state_prof = str(state.get("profile_name") or "").strip()
    if sid != info_sid and not (info_prof and state_prof == info_prof):
        return None
    return {
        **info,
        "session_id": sid,
        "profile_name": state.get("profile_name"),
        "state": state,
    }


class ProfileInUseError(RuntimeError):
    """Raised when attempting to run a second brain or delete/reset an active profile."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        profile_name: str | None = None,
        brain_info: dict[str, Any] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.profile_name = profile_name
        self.brain_info = dict(brain_info) if isinstance(brain_info, dict) else None
        target = f"档位 '{profile_name}'" if profile_name else f"目录 '{self.data_dir}'"
        details: list[str] = []
        if self.brain_info:
            if self.brain_info.get("pid"):
                details.append(f"PID={self.brain_info['pid']}")
            if self.brain_info.get("gateway_url"):
                details.append(f"网关={self.brain_info['gateway_url']}")
            if self.brain_info.get("lab_url"):
                details.append(f"实验台={self.brain_info['lab_url']}")
        info_str = f"（{'，'.join(details)}）" if details else ""
        super().__init__(
            f"{target} 已有常驻大脑在运行{info_str}，为避免双开损坏记忆文件已阻止启动。"
            f"请改用 `chat` / `shell chat` / `shell qq` / `shell cli` 接入该大脑，或先停止已有进程。"
        )


class BrainInstanceLock:
    """Exclusive OS + in-process lock guaranteeing at most one LabSession per data directory."""

    def __init__(self, data_dir: Path, norm_key: str, fh: Any) -> None:
        self.data_dir = data_dir
        self._norm_key = norm_key
        self._fh: Any = fh
        self._lock_path = data_dir / BRAIN_LOCK_FILENAME
        self._info_path = data_dir / BRAIN_INFO_FILENAME
        self._released = False

    @classmethod
    def acquire(cls, data_dir: str | Path, *, profile_name: str | None = None) -> BrainInstanceLock:
        target_dir = Path(data_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        norm_key = _lock_key(target_dir)
        with _IN_PROCESS_GUARD:
            if norm_key in _IN_PROCESS_LOCKS:
                raise ProfileInUseError(
                    target_dir,
                    profile_name=profile_name,
                    brain_info=read_brain_info(target_dir),
                )
        lock_path = target_dir / BRAIN_LOCK_FILENAME
        fh = lock_path.open("a+b")
        try:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"1")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            try:
                fh.close()
            except OSError:
                pass
            raise ProfileInUseError(
                target_dir,
                profile_name=profile_name,
                brain_info=read_brain_info(target_dir),
            ) from exc

        with _IN_PROCESS_GUARD:
            if norm_key in _IN_PROCESS_LOCKS:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fh.close()
                except OSError:
                    pass
                raise ProfileInUseError(
                    target_dir,
                    profile_name=profile_name,
                    brain_info=read_brain_info(target_dir),
                )
            _IN_PROCESS_LOCKS.add(norm_key)
        return cls(target_dir, norm_key, fh)

    def write_info(self, info: dict[str, Any]) -> None:
        if self._released:
            return
        try:
            _write_json_atomic(self._info_path, dict(info))
        except OSError:
            pass

    def clear_info(self) -> None:
        try:
            if self._info_path.is_file():
                self._info_path.unlink()
        except OSError:
            pass

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self.clear_info()
        fh = self._fh
        self._fh = None
        if fh is not None:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass
        try:
            if self._lock_path.is_file():
                self._lock_path.unlink()
        except OSError:
            pass
        with _IN_PROCESS_GUARD:
            _IN_PROCESS_LOCKS.discard(self._norm_key)


class ProfileManager:
    """Manages isolated MSub save environments under <root_dir>/envs/<name>."""

    def __init__(self, root_dir: str | Path = "data") -> None:
        self.root_dir = Path(root_dir)
        self.envs_dir = self.root_dir / "envs"
        self.active_file = self.root_dir / "active_env.txt"
        self.shared_gmail_dir = self.root_dir / "gmail"

    def env_dir(self, name: str) -> Path:
        return self.envs_dir / validate_env_name(name)

    def env_exists(self, name: str) -> bool:
        target = self.env_dir(name)
        return (target / "env.json").is_file() or target.is_dir()

    def _read_active_raw(self) -> str:
        if not self.active_file.is_file():
            return ""
        try:
            return self.active_file.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def migrate_legacy_root_if_needed(self) -> bool:
        """Non-destructively move legacy root memory/sessions/tracks into envs/legacy."""
        legacy_sources = [self.root_dir / sub for sub in _LEGACY_SUBDIRS]
        if not any(_dir_has_content(p) for p in legacy_sources):
            return False

        legacy_dir = self.envs_dir / LEGACY_ENV
        legacy_dir.mkdir(parents=True, exist_ok=True)
        for sub in _LEGACY_SUBDIRS:
            src = self.root_dir / sub
            if _dir_has_content(src):
                _move_tree_best_effort(src, legacy_dir / sub)
            (legacy_dir / sub).mkdir(parents=True, exist_ok=True)

        meta_path = legacy_dir / "env.json"
        if not meta_path.is_file():
            _write_json_atomic(
                meta_path,
                {
                    "name": LEGACY_ENV,
                    "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "description": "旧版根目录自动迁移存档",
                    "cloned_from": None,
                },
            )
        return True

    def ensure_default_envs(self) -> None:
        self.migrate_legacy_root_if_needed()
        self.create_env(DEFAULT_CHAT_ENV, description="默认日常对话存档", exist_ok=True)
        cur = self._read_active_raw()
        valid_cur = False
        if cur:
            try:
                clean = validate_env_name(cur)
                valid_cur = self.env_exists(clean)
            except ValueError:
                valid_cur = False
        if not valid_cur:
            _write_text_atomic(self.active_file, f"{DEFAULT_CHAT_ENV}\n")

    def get_active_env(self) -> str:
        self.ensure_default_envs()
        cur = self._read_active_raw()
        try:
            clean = validate_env_name(cur)
            if self.env_exists(clean):
                return clean
        except ValueError:
            pass
        return DEFAULT_CHAT_ENV

    def set_active_env(self, name: str) -> EnvInfo:
        clean = validate_env_name(name)
        self.ensure_default_envs()
        if not self.env_exists(clean):
            raise FileNotFoundError(f"存档环境 '{clean}' 不存在，请先执行 env create {clean}")
        _write_text_atomic(self.active_file, f"{clean}\n")
        return self.get_env_info(clean)

    def create_env(
        self,
        name: str,
        *,
        clone_from: str | None = None,
        description: str = "",
        exist_ok: bool = False,
    ) -> EnvInfo:
        clean = validate_env_name(name)
        target = self.env_dir(clean)
        if target.exists():
            if not exist_ok:
                raise FileExistsError(f"存档环境 '{clean}' 已存在")
            for sub in _ENV_SUBDIRS:
                (target / sub).mkdir(parents=True, exist_ok=True)
            dotenv_target = target / ENV_DOTENV_FILENAME
            if not dotenv_target.is_file():
                _write_text_atomic(dotenv_target, PROFILE_DOTENV_TEMPLATE)
            meta_path = target / "env.json"
            if not meta_path.is_file():
                _write_json_atomic(
                    meta_path,
                    {
                        "name": clean,
                        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "description": description,
                        "cloned_from": None,
                    },
                )
            return self.get_env_info(clean)

        clean_src: str | None = None
        if clone_from is not None and str(clone_from).strip():
            clean_src = validate_env_name(clone_from)
            if not self.env_exists(clean_src):
                raise FileNotFoundError(f"源存档环境 '{clean_src}' 不存在")
            src_dir = self.env_dir(clean_src)
            target.mkdir(parents=True, exist_ok=True)
            for sub in _CLONE_SUBDIRS:
                src_sub = src_dir / sub
                if src_sub.is_dir():
                    shutil.copytree(src_sub, target / sub, dirs_exist_ok=True)
            src_persona = src_dir / PERSONA_FILENAME
            if src_persona.is_file():
                shutil.copy2(src_persona, target / PERSONA_FILENAME)

        for sub in _ENV_SUBDIRS:
            (target / sub).mkdir(parents=True, exist_ok=True)

        dotenv_target = target / ENV_DOTENV_FILENAME
        if not dotenv_target.is_file():
            _write_text_atomic(dotenv_target, PROFILE_DOTENV_TEMPLATE)

        _write_json_atomic(
            target / "env.json",
            {
                "name": clean,
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "description": description or (f"克隆自 {clean_src}" if clean_src else ""),
                "cloned_from": clean_src,
            },
        )
        return self.get_env_info(clean)

    def remove_env(self, name: str) -> bool:
        clean = validate_env_name(name)
        target = self.env_dir(clean)
        if not target.exists():
            return False
        if is_profile_locked_in_process(target) or discover_running_brain(target) is not None:
            raise ProfileInUseError(
                target,
                profile_name=clean,
                brain_info=read_brain_info(target),
            )
        assert target.resolve().parent == self.envs_dir.resolve()
        shutil.rmtree(target)
        self.ensure_default_envs()
        return True

    def reset_env(self, name: str) -> EnvInfo:
        clean = validate_env_name(name)
        if not self.env_exists(clean):
            raise FileNotFoundError(f"存档环境 '{clean}' 不存在")
        target = self.env_dir(clean)
        if is_profile_locked_in_process(target) or discover_running_brain(target) is not None:
            raise ProfileInUseError(
                target,
                profile_name=clean,
                brain_info=read_brain_info(target),
            )
        for sub in ("memory", "sessions"):
            sub_path = target / sub
            if sub_path.exists():
                shutil.rmtree(sub_path)
            sub_path.mkdir(parents=True, exist_ok=True)
        return self.get_env_info(clean)

    def persona_path(self, name: str) -> Path:
        return self.env_dir(name) / PERSONA_FILENAME

    def dotenv_path(self, name: str) -> Path:
        return self.env_dir(name) / ENV_DOTENV_FILENAME

    def get_persona(self, name: str, *, include_global_fallback: bool = False) -> str:
        clean = validate_env_name(name)
        if not self.env_exists(clean):
            raise FileNotFoundError(f"存档环境 '{clean}' 不存在")
        return load_persona_from_dir(
            self.env_dir(clean),
            fallback_root=self.root_dir if include_global_fallback else None,
        )

    def set_persona(self, name: str, text: str) -> Path:
        clean = validate_env_name(name)
        if not self.env_exists(clean):
            raise FileNotFoundError(f"存档环境 '{clean}' 不存在")
        clean_text = str(text or "").strip()
        if len(clean_text) > MAX_PERSONA_CHARS:
            raise ValueError(f"人格提示词不能超过 {MAX_PERSONA_CHARS} 字（当前 {len(clean_text)} 字）")
        target = self.persona_path(clean)
        if not clean_text:
            if target.is_file():
                target.unlink()
            return target
        _write_text_atomic(target, f"{clean_text}\n")
        return target

    def clear_persona(self, name: str) -> bool:
        clean = validate_env_name(name)
        if not self.env_exists(clean):
            raise FileNotFoundError(f"存档环境 '{clean}' 不存在")
        target = self.persona_path(clean)
        if not target.is_file():
            return False
        target.unlink()
        return True

    def get_env_info(self, name: str, *, _active_name: str | None = None) -> EnvInfo:
        clean = validate_env_name(name)
        target = self.env_dir(clean)
        if not target.exists():
            raise FileNotFoundError(f"存档环境 '{clean}' 不存在")
        active_name = _active_name if _active_name is not None else (self._read_active_raw() or DEFAULT_CHAT_ENV)
        description = ""
        created_at = ""
        cloned_from: str | None = None
        meta_path = target / "env.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict):
                    description = str(meta.get("description") or "")
                    created_at = str(meta.get("created_at") or "")
                    raw_cf = meta.get("cloned_from")
                    cloned_from = str(raw_cf).strip() or None if raw_cf else None
            except (OSError, ValueError):
                pass
        return EnvInfo(
            name=clean,
            path=target,
            active=(clean == active_name),
            description=description,
            created_at=created_at,
            cloned_from=cloned_from,
            memory_count=_count_memories(target),
            archive_count=_count_archives(target),
            session_count=_count_sessions(target),
            has_persona=_has_persona_file(target),
            has_dotenv=_has_dotenv_overrides(target),
        )

    def list_envs(self) -> list[EnvInfo]:
        self.ensure_default_envs()
        active = self.get_active_env()
        items: list[EnvInfo] = []
        if self.envs_dir.is_dir():
            for child in sorted(self.envs_dir.iterdir(), key=lambda p: p.name.lower()):
                if not child.is_dir():
                    continue
                try:
                    validate_env_name(child.name)
                except ValueError:
                    continue
                items.append(self.get_env_info(child.name, _active_name=active))

        def _sort_key(info: EnvInfo) -> tuple[int, str]:
            rank = 0 if info.name == DEFAULT_CHAT_ENV else (1 if info.name == DEFAULT_LAB_ENV else 2)
            return (rank, info.name.lower())

        items.sort(key=_sort_key)
        return items

    def resolve_for_chat(self, env_name: str | None = None) -> EnvInfo:
        self.ensure_default_envs()
        target_name = (
            validate_env_name(env_name)
            if (env_name is not None and str(env_name).strip())
            else self.get_active_env()
        )
        if target_name == DEFAULT_CHAT_ENV and not self.env_exists(target_name):
            return self.create_env(DEFAULT_CHAT_ENV, description="默认日常对话存档", exist_ok=True)
        if not self.env_exists(target_name):
            raise FileNotFoundError(
                f"存档环境 '{target_name}' 不存在，请先创建：python -m msub env create {target_name}"
            )
        return self.get_env_info(target_name)

    def resolve_for_lab(self, env_name: str | None = None) -> EnvInfo:
        self.ensure_default_envs()
        target_name = (
            validate_env_name(env_name)
            if (env_name is not None and str(env_name).strip())
            else DEFAULT_LAB_ENV
        )
        if target_name == DEFAULT_LAB_ENV and not self.env_exists(target_name):
            return self.create_env(DEFAULT_LAB_ENV, description="实验台默认沙盒存档", exist_ok=True)
        if not self.env_exists(target_name):
            raise FileNotFoundError(
                f"存档环境 '{target_name}' 不存在，请先创建：python -m msub env create {target_name}"
            )
        return self.get_env_info(target_name)
