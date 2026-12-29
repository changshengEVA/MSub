"""Zero-dependency Gmail real-time perceptual shell with anti-explosion cursor and digesting."""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from collections.abc import Callable
import json
import os
from pathlib import Path
import time
from typing import Any

from msub.adapters.config import LabConfig, MailShellConfig
from msub.adapters.gmail import (
    GmailClient,
    GmailError,
    GmailMessageEnvelope,
    GmailOAuthManager,
    load_touched_threads,
    resolve_gmail_credentials,
)
from msub.shells.base import GatewayShellClient

_MAX_SEEN_IDS = 512
_MAX_FETCH_PER_POLL = 15
_MAX_DIGEST_LINES = 5


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _short(text: str, limit: int) -> str:
    clean = " ".join(str(text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


class GmailShell:
    """Stateless perceptual peripheral shell monitoring Gmail inbox edges via REST history cursors.

    Registers purely as a sensor (channels={}, sensors={sensor_id: ...}) so the brain's
    unconscious container stays in 0-polling IDLE_SLEEP when quiet and local volitions keep working.
    """

    def __init__(
        self,
        config: LabConfig,
        *,
        mail_config: MailShellConfig | None = None,
        data_dir: str | Path = "data",
        shared_gmail_dir: str | Path | None = None,
        cursor_path: str | Path | None = None,
        client: GmailClient | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ) -> None:
        self._config = config
        self.mail_config = mail_config if mail_config is not None else config.mail
        self._data_dir = Path(data_dir)
        self._cursor_path = (
            Path(cursor_path)
            if cursor_path is not None
            else (self._data_dir / "gmail" / "cursor.json")
        )
        self._clock_fn = clock_fn
        self._log = log

        if client is not None:
            self._client = client
        else:
            gmail_cfg, token_path = resolve_gmail_credentials(
                config,
                self._data_dir,
                shared_gmail_dir=shared_gmail_dir,
            )
            if gmail_cfg is None:
                raise ValueError(
                    "尚未配置 Gmail OAuth 凭证：请将桌面应用 client_secret.json 放入 "
                    f"{self._data_dir / 'gmail' / 'client_secret.json'}，"
                    "或在 .env 中设置 MSUB_GMAIL_CREDENTIALS / MSUB_GMAIL_CLIENT_ID + MSUB_GMAIL_CLIENT_SECRET。"
                )
            oauth = GmailOAuthManager(gmail_cfg, token_path)
            self._client = GmailClient(oauth, proxy_url=gmail_cfg.proxy_url)

        self._sensor_id = self.mail_config.sensor_id.strip().lower() or "mail_gmail"
        self.gateway = GatewayShellClient(
            self.mail_config.gateway_url,
            channels={},
            sensors={self._sensor_id: "Gmail 收件箱实时新邮件感知"},
            modalities=("text",),
            log=log,
        )

        self._email_address: str = ""
        self._history_id: str = ""
        self._last_internal_date_ms: int = 0
        self._seen_ids: OrderedDict[str, None] = OrderedDict()
        self._deferred: OrderedDict[str, GmailMessageEnvelope] = OrderedDict()
        self._pending_history_id: str = ""
        self._pending_last_ms: int = 0
        self._pending_overflow_count: int = 0
        self._pulse_timestamps: deque[float] = deque()
        self._profile_synced: bool = False
        self._stop_event = asyncio.Event()

        self._load_cursor()

    @property
    def sensor_id(self) -> str:
        return self._sensor_id

    @property
    def cursor_path(self) -> Path:
        return self._cursor_path

    def _load_cursor(self) -> None:
        if not self._cursor_path.is_file():
            return
        try:
            raw = json.loads(self._cursor_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        self._email_address = str(raw.get("email_address") or "").strip().lower()
        self._history_id = str(raw.get("history_id") or "").strip()
        try:
            self._last_internal_date_ms = int(raw.get("last_internal_date_ms") or 0)
        except (TypeError, ValueError):
            self._last_internal_date_ms = 0
        seen_raw = raw.get("seen_ids")
        if isinstance(seen_raw, list):
            for mid in seen_raw[-_MAX_SEEN_IDS:]:
                clean = str(mid or "").strip()
                if clean:
                    self._seen_ids[clean] = None

    def _save_cursor(self) -> None:
        payload = {
            "email_address": self._email_address,
            "history_id": self._history_id,
            "last_internal_date_ms": self._last_internal_date_ms,
            "seen_ids": list(self._seen_ids.keys())[-_MAX_SEEN_IDS:],
        }
        try:
            _write_json_atomic(self._cursor_path, payload)
        except OSError as exc:
            self._log(f"[mail] 保存游标失败：{type(exc).__name__}: {exc}")

    def _mark_seen(self, msg_id: str) -> None:
        clean = str(msg_id or "").strip()
        if not clean:
            return
        self._seen_ids[clean] = None
        self._seen_ids.move_to_end(clean)
        while len(self._seen_ids) > _MAX_SEEN_IDS:
            self._seen_ids.popitem(last=False)

    def _is_vip(self, env: GmailMessageEnvelope) -> bool:
        if not self.mail_config.vip_senders:
            return False
        s_email = env.sender_email.lower()
        s_full = env.sender.lower()
        for pat in self.mail_config.vip_senders:
            p = pat.strip().lower()
            if not p:
                continue
            if p.startswith("@"):
                if s_email.endswith(p):
                    return True
            elif s_email == p or p in s_full:
                return True
        return False

    def _is_self_sent(self, env: GmailMessageEnvelope) -> bool:
        if not self._email_address:
            return False
        return env.sender_email == self._email_address

    def _classify_envelope(
        self,
        env: GmailMessageEnvelope,
        touched_threads: set[str],
    ) -> tuple[str, float, str]:
        is_vip = self._is_vip(env)
        is_touched = bool(env.thread_id and env.thread_id in touched_threads)
        recipient_text = f"{env.to} {env.cc}".lower()
        is_direct_reply = bool(
            env.in_reply_to
            and not env.is_list_or_bulk
            and (not self._email_address or self._email_address in recipient_text)
        )
        if is_vip or is_touched or is_direct_reply:
            role = "vip_mail" if is_vip else "external_mail"
            return "work", 0.80, role
        if "IMPORTANT" in env.label_ids:
            return "env", 0.68, "external_mail"
        return "env", 0.62, "external_mail"

    def _format_single_envelope(self, env: GmailMessageEnvelope) -> str:
        snippet = f" — {_short(env.snippet, 120)}" if env.snippet else ""
        return (
            f"（新邮件）[id={env.message_id}, thread={env.thread_id}] "
            f"{env.date_str} | {env.sender} | {_short(env.subject, 80)}{snippet}"
        )

    def _format_thread_bundle(self, envs: list[GmailMessageEnvelope]) -> str:
        if len(envs) == 1:
            return self._format_single_envelope(envs[0])
        latest = envs[-1]
        snippet = f" — {_short(latest.snippet, 100)}" if latest.snippet else ""
        return (
            f"（新邮件串 · {len(envs)} 封更新）[id={latest.message_id}, thread={latest.thread_id}] "
            f"{latest.date_str} | {latest.sender} | {_short(latest.subject, 80)}{snippet}"
        )

    async def _sync_identity_if_needed(self, account_email: str) -> None:
        if not account_email or not self.gateway.is_connected:
            return
        await self.gateway.update_channels(
            {},
            sensors={self._sensor_id: "Gmail 收件箱实时新邮件感知"},
            self_identity={"platform": "gmail", "self_id": account_email},
        )
        self._profile_synced = True

    async def _cold_start(self, *, profile_override: dict[str, Any] | None = None) -> int:
        profile = profile_override if profile_override is not None else await self._client.get_profile()
        account_email = str(profile.get("emailAddress") or "").strip().lower()
        history_id = str(profile.get("historyId") or "").strip()
        if not history_id:
            raise GmailError("Gmail profile missing historyId")

        self._email_address = account_email
        await self._sync_identity_if_needed(account_email)

        emitted = 0
        max_date_ms = 0
        fetched_ids: list[str] = []

        if self.mail_config.startup_summary:
            ids, est = await self._client.list_message_ids(
                "label:INBOX is:unread newer_than:7d",
                limit=8,
            )
            fetched_ids = list(ids)
            touched = load_touched_threads(self._data_dir)
            if ids:
                envs = await self._client.fetch_message_envelopes(ids)
                filtered: list[GmailMessageEnvelope] = []
                for env in envs:
                    if env.internal_date_ms > max_date_ms:
                        max_date_ms = env.internal_date_ms
                    if self._is_self_sent(env):
                        continue
                    if (
                        self.mail_config.ignore_promotions
                        and env.is_list_or_bulk
                        and not self._is_vip(env)
                        and env.thread_id not in touched
                    ):
                        continue
                    filtered.append(env)

                if filtered:
                    filtered.sort(key=lambda e: e.internal_date_ms, reverse=True)
                    top = filtered[:3]
                    lines = [
                        f"- [id={e.message_id}] {e.sender} | {_short(e.subject, 60)}"
                        for e in top
                    ]
                    count_label = max(est, len(filtered))
                    text = (
                        f"（邮箱态势）Gmail 感知已上线，近 7 天收件箱约有 {count_label} 封未读邮件，"
                        f"已从此刻起监听新邮件；最近 {len(top)} 封摘要：\n"
                        + "\n".join(lines)
                    )
                    ok = await self.gateway.send_sensory(
                        {
                            "modality": "text",
                            "stimulus_kind": "env",
                            "origin": self._sensor_id,
                            "u0": 0.55,
                            "percept_id": f"{self._sensor_id}:startup",
                            "coalesce": True,
                            "text": text,
                            "meta": {
                                "platform": "gmail",
                                "channel_scope": "mail",
                                "sender_role": "external_mail",
                                "startup_summary": True,
                                "unread_estimate": count_label,
                            },
                        },
                        wait_ack=True,
                    )
                    if not ok:
                        return 0
                    emitted = 1
                    self._pulse_timestamps.append(self._clock_fn())

        for mid in fetched_ids:
            self._mark_seen(mid)
        self._history_id = history_id
        self._pending_history_id = history_id
        if max_date_ms > self._last_internal_date_ms:
            self._last_internal_date_ms = max_date_ms
        self._save_cursor()
        return emitted

    def _prune_pulses(self, now_mono: float) -> None:
        cutoff = now_mono - 60.0
        while self._pulse_timestamps and self._pulse_timestamps[0] <= cutoff:
            self._pulse_timestamps.popleft()

    async def poll_once(self) -> int:
        """Execute one incremental Gmail watch tick. Returns number of sensory pulses emitted."""
        if not self.gateway.is_connected:
            return 0

        if not self._history_id:
            return await self._cold_start()

        if not self._profile_synced:
            profile = await self._client.get_profile()
            cur_email = str(profile.get("emailAddress") or "").strip().lower()
            if cur_email and self._email_address and cur_email != self._email_address:
                self._seen_ids.clear()
                self._deferred.clear()
                self._pending_overflow_count = 0
                self._last_internal_date_ms = 0
                return await self._cold_start(profile_override=profile)
            if cur_email and not self._email_address:
                self._email_address = cur_email
            await self._sync_identity_if_needed(self._email_address)

        added_ids, latest_hid, expired = await self._client.list_history_added_ids(
            self._history_id,
            label_id="INBOX",
        )
        if expired:
            profile = await self._client.get_profile()
            latest_hid = str(profile.get("historyId") or "").strip() or self._history_id
            min_epoch = int(time.time()) - 3 * 86400
            if self._last_internal_date_ms > 0:
                after_epoch = max(min_epoch, int(self._last_internal_date_ms // 1000) - 60)
            else:
                after_epoch = int(time.time()) - 3600
            added_ids, _ = await self._client.list_message_ids(
                f"label:INBOX after:{after_epoch}",
                limit=25,
            )

        if latest_hid:
            self._pending_history_id = latest_hid

        touched_threads = load_touched_threads(self._data_dir)
        unseen_ids = [
            mid for mid in added_ids if mid not in self._seen_ids and mid not in self._deferred
        ]

        if len(unseen_ids) > _MAX_FETCH_PER_POLL:
            overflow_ids = unseen_ids[:-_MAX_FETCH_PER_POLL]
            for oid in overflow_ids:
                self._mark_seen(oid)
            self._pending_overflow_count += len(overflow_ids)
            fetch_ids = unseen_ids[-_MAX_FETCH_PER_POLL:]
        else:
            fetch_ids = unseen_ids

        if fetch_ids:
            envs = await self._client.fetch_message_envelopes(fetch_ids)
            envs.sort(key=lambda e: (e.internal_date_ms, e.message_id))
            for env in envs:
                if env.internal_date_ms > self._pending_last_ms:
                    self._pending_last_ms = env.internal_date_ms
                if self._is_self_sent(env):
                    self._mark_seen(env.message_id)
                    continue
                if (
                    self.mail_config.ignore_promotions
                    and env.is_list_or_bulk
                    and not self._is_vip(env)
                    and env.thread_id not in touched_threads
                ):
                    self._mark_seen(env.message_id)
                    continue
                self._deferred[env.message_id] = env

        if not self._deferred:
            if self._pending_overflow_count == 0:
                if self._pending_history_id and self._pending_history_id != self._history_id:
                    self._history_id = self._pending_history_id
                if self._pending_last_ms > self._last_internal_date_ms:
                    self._last_internal_date_ms = self._pending_last_ms
                self._save_cursor()
                return 0

        now_mono = self._clock_fn()
        self._prune_pulses(now_mono)
        budget = max(0, self.mail_config.max_pulses_per_min - len(self._pulse_timestamps))

        pending_list = list(self._deferred.values())
        classifications = {
            env.message_id: self._classify_envelope(env, touched_threads)
            for env in pending_list
        }
        has_urgent = any(u0 >= 0.78 for _, u0, _ in classifications.values())
        if budget == 0 and not has_urgent:
            # Rate-limited without urgent mail: retain deferred batch & cursor for the next window.
            return 0

        thread_groups: OrderedDict[str, list[GmailMessageEnvelope]] = OrderedDict()
        for env in pending_list:
            key = env.thread_id or env.message_id
            thread_groups.setdefault(key, []).append(env)

        use_digest = (
            len(pending_list) > self.mail_config.max_individual_burst
            or self._pending_overflow_count > 0
            or len(thread_groups) > max(1, budget)
        )

        emitted = 0
        if use_digest:
            max_u0 = max((c[1] for c in classifications.values()), default=0.62)
            stim = "work" if max_u0 >= 0.78 else "env"
            sender_role = (
                "vip_mail"
                if any(c[2] == "vip_mail" for c in classifications.values())
                else "external_mail"
            )
            ranked = sorted(
                pending_list,
                key=lambda e: (classifications[e.message_id][1], e.internal_date_ms),
                reverse=True,
            )
            top = ranked[:_MAX_DIGEST_LINES]
            total_count = len(pending_list) + self._pending_overflow_count
            lines = [
                f"- [id={e.message_id}] {e.sender} | {_short(e.subject, 64)}"
                + (f" — {_short(e.snippet, 60)}" if e.snippet else "")
                for e in top
            ]
            digest_text = (
                f"（新邮件汇总 · 共 {total_count} 封）以下为最值得关注的 {len(top)} 封：\n"
                + "\n".join(lines)
            )
            if total_count > len(top):
                digest_text += f"\n…等共 {total_count} 封新增邮件（如需查看详情可调用 gmail_read / gmail_recent）"
            ok = await self.gateway.send_sensory(
                {
                    "modality": "text",
                    "stimulus_kind": stim,
                    "origin": self._sensor_id,
                    "u0": max_u0,
                    "percept_id": f"{self._sensor_id}:digest",
                    "coalesce": True,
                    "text": digest_text,
                    "meta": {
                        "platform": "gmail",
                        "channel_scope": "mail",
                        "sender_role": sender_role,
                        "digest": True,
                        "mail_count": total_count,
                    },
                },
                wait_ack=True,
            )
            if not ok:
                return 0
            emitted = 1
            self._pulse_timestamps.append(now_mono)
            for env in pending_list:
                self._mark_seen(env.message_id)
                self._deferred.pop(env.message_id, None)
            self._pending_overflow_count = 0
        else:
            for tid, grp in list(thread_groups.items()):
                grp_cls = [classifications[e.message_id] for e in grp]
                max_u0 = max(c[1] for c in grp_cls)
                stim = "work" if max_u0 >= 0.78 else "env"
                sender_role = "vip_mail" if any(c[2] == "vip_mail" for c in grp_cls) else "external_mail"
                latest = grp[-1]
                ok = await self.gateway.send_sensory(
                    {
                        "modality": "text",
                        "stimulus_kind": stim,
                        "origin": self._sensor_id,
                        "u0": max_u0,
                        "percept_id": f"{self._sensor_id}:thread:{tid}",
                        "coalesce": True,
                        "text": self._format_thread_bundle(grp),
                        "meta": {
                            "platform": "gmail",
                            "channel_scope": "mail",
                            "sender_role": sender_role,
                            "sender_name": latest.sender,
                            "sender_email": latest.sender_email,
                            "message_id": latest.message_id,
                            "thread_id": latest.thread_id,
                            "subject": latest.subject,
                        },
                    },
                    wait_ack=True,
                )
                if not ok:
                    break
                emitted += 1
                self._pulse_timestamps.append(now_mono)
                for e in grp:
                    self._mark_seen(e.message_id)
                    self._deferred.pop(e.message_id, None)

        if not self._deferred and self._pending_overflow_count == 0:
            if self._pending_history_id:
                self._history_id = self._pending_history_id
            if self._pending_last_ms > self._last_internal_date_ms:
                self._last_internal_date_ms = self._pending_last_ms
        self._save_cursor()
        return emitted

    async def _run_poll_loop(self) -> None:
        base_interval = self.mail_config.poll_interval_s
        max_interval = self.mail_config.idle_max_interval_s
        cur_interval = base_interval

        while not self._stop_event.is_set():
            if not self.gateway.connected_event.is_set():
                try:
                    await asyncio.wait_for(self.gateway.connected_event.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    continue
                if self._stop_event.is_set():
                    break

            try:
                pulses = await self.poll_once()
                if pulses > 0:
                    cur_interval = base_interval
                else:
                    cur_interval = min(max_interval, cur_interval * 1.25)
            except asyncio.CancelledError:
                break
            except (GmailError, OSError, ValueError) as exc:
                self._log(f"[mail] 邮件感知轮询异常：{type(exc).__name__}: {exc}")
                cur_interval = min(max_interval, max(base_interval, cur_interval * 1.5))
            except Exception as exc:
                self._log(f"[mail] 邮件感知意外异常：{type(exc).__name__}: {exc}")
                cur_interval = min(max_interval, max(base_interval, cur_interval * 1.5))

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=cur_interval)
            except asyncio.TimeoutError:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        self.gateway.stop()

    async def close(self) -> None:
        self._stop_event.set()
        await self.gateway.close()

    async def run_forever(self) -> None:
        gw_task = asyncio.create_task(self.gateway.run_forever())
        poll_task = asyncio.create_task(self._run_poll_loop())
        try:
            await asyncio.gather(gw_task, poll_task)
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        finally:
            gw_task.cancel()
            poll_task.cancel()
            await asyncio.gather(gw_task, poll_task, return_exceptions=True)
            await self.close()
