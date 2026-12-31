"""LabSession wrapping the real MSub kernel, RealTimeAsyncClock, and trace stream."""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import os
from pathlib import Path
import time
from typing import Any
import uuid

from msub.adapters import (
    CalendarToolSuite,
    ClockTool,
    EmbeddingClient,
    GmailToolSuite,
    LabConfig,
    OpenAIStreamBackend,
    WeatherTool,
    WebToolSuite,
)
from msub.contracts.clock import CancelHandle
from msub.core import (
    RealTimeAsyncClock,
    TraceLog,
    TraceRecord,
    UnconsciousContainer,
    ValveParams,
    WorldSyncCalibrator,
)
from msub.profiles import (
    MAX_PERSONA_CHARS,
    PERSONA_FILENAME,
    BrainInstanceLock,
    load_persona_from_dir,
)
from msub.lab.tracks import (
    RandomEnvTrack,
    list_builtin_tracks,
    load_builtin_track,
    schedule_track,
    validate_track,
)
from msub.subsystems import (
    ActionSubsystem,
    AuditorySensorySubsystem,
    DriveSubsystem,
    EmbeddingMemoryStore,
    EmbeddingRelevanceScorer,
    EntityKnowledgeGraph,
    IntentionSubsystem,
    KeywordMemoryStore,
    LLMClosureJudge,
    LLMConflictJudge,
    LLMConsolidator,
    LLMIntentionExtractor,
    LLMPolicyExtractor,
    MemorySubsystem,
    PolicySubsystem,
    ReasoningSubsystem,
    RuleConsolidator,
    SqliteMarkdownArchiveStore,
    TemplateBackend,
    TextSensorySubsystem,
    VisualSensorySubsystem,
)

START_SIM_MS = 21 * 3_600_000 + 40 * 60_000  # Day 1 21:40:00


class LabSession:
    """Owns one live experiment session running on the asyncio event loop."""

    def __init__(
        self,
        config: LabConfig,
        *,
        backend: str = "template",
        memory: str | None = None,
        data_dir: str | Path = "data",
        env_random: bool = True,
        seed_default_drive: bool = True,
        profile_name: str | None = None,
        shared_gmail_dir: str | Path | None = None,
        persona: str | None = None,
        fallback_persona_root: str | Path | None = None,
        env_path: str | Path | None = None,
        auto_backend: bool = False,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._config = config
        self._requested_backend = backend
        self._auto_backend = bool(auto_backend)
        self._requested_memory = memory
        self._data_dir = Path(data_dir)
        self._loop = loop
        self._seed_default_drive = bool(seed_default_drive)
        self._profile_name: str | None = (str(profile_name).strip() or None) if profile_name else None
        self._shared_gmail_dir: Path | None = Path(shared_gmail_dir) if shared_gmail_dir is not None else None
        self._explicit_persona: str | None = persona
        self._fallback_persona_root: Path | None = (
            Path(fallback_persona_root) if fallback_persona_root is not None else None
        )
        self._env_path: Path | None = Path(env_path) if env_path is not None else None

        self._session_id: str = ""
        self._backend_label: str = ""
        self._memory_label: str = ""
        self._env_random_enabled: bool = bool(env_random)
        self._reset_listeners: list[Callable[[], None]] = []
        self._trace_listeners: list[Callable[[TraceRecord], None]] = []
        self._action_listeners: list[Callable[[str, dict[str, Any]], None]] = []
        self._available_channels: dict[str, str] = {}
        self._reality_state: dict[str, Any] = {}
        self._local_modalities: list[str] = []
        self._local_sensors: dict[str, str] = {}
        self._track_handles: list[CancelHandle] = []
        self._track_refs: dict[str, str] = {}

        self.clock: RealTimeAsyncClock
        self.trace: TraceLog
        self.text_sensory: TextSensorySubsystem
        self.visual_sensory: VisualSensorySubsystem
        self.auditory_sensory: AuditorySensorySubsystem
        self.archive: SqliteMarkdownArchiveStore
        self.knowledge_graph: EntityKnowledgeGraph
        self.memory: MemorySubsystem
        self.reasoning: ReasoningSubsystem
        self.intention: IntentionSubsystem
        self.policy: PolicySubsystem
        self.drive: DriveSubsystem
        self.action: ActionSubsystem
        self.container: UnconsciousContainer
        self.env_track: RandomEnvTrack

        self._endpoint_info: dict[str, Any] | None = None
        self._brain_lock: BrainInstanceLock | None = BrainInstanceLock.acquire(
            self._data_dir, profile_name=self._profile_name
        )
        try:
            self._build_runtime()
        except BaseException:
            self._brain_lock.release()
            self._brain_lock = None
            raise

    @classmethod
    async def create(
        cls,
        config: LabConfig,
        *,
        backend: str = "template",
        memory: str | None = None,
        data_dir: str | Path = "data",
        env_random: bool = True,
        seed_default_drive: bool = True,
        profile_name: str | None = None,
        shared_gmail_dir: str | Path | None = None,
        persona: str | None = None,
        fallback_persona_root: str | Path | None = None,
        env_path: str | Path | None = None,
        auto_backend: bool = False,
    ) -> LabSession:
        # Always construct RealTimeAsyncClock inside the running event loop.
        loop = asyncio.get_running_loop()
        return cls(
            config,
            backend=backend,
            memory=memory,
            data_dir=data_dir,
            env_random=env_random,
            seed_default_drive=seed_default_drive,
            profile_name=profile_name,
            shared_gmail_dir=shared_gmail_dir,
            persona=persona,
            fallback_persona_root=fallback_persona_root,
            env_path=env_path,
            auto_backend=auto_backend,
            loop=loop,
        )

    def _resolve_backend(self) -> tuple[Any, str]:
        choice = self._requested_backend
        if self._auto_backend:
            choice = "llm" if self._config.llm is not None else "template"
        if choice == "llm":
            if self._config.llm is None:
                raise ValueError("LLM backend requested but MSUB_LLM_* is not completely configured in .env")
            label = f"LLM 流式 ({self._config.llm.model})"
            if self._config.vlm is not None:
                label = f"{label} + VLM ({self._config.vlm.model})"
            return OpenAIStreamBackend(self._config.llm, vlm_endpoint=self._config.vlm), label
        return TemplateBackend(pace_ms=600), "占位模板（未接入 LLM）"

    def _resolve_memory_store(self) -> tuple[Any, str]:
        choice = self._requested_memory
        if choice is None:
            choice = "embedding" if self._config.embedding is not None else "keyword"
        if choice == "embedding":
            if self._config.embedding is None:
                return KeywordMemoryStore(), "关键词记忆（降级：未配置 Embedding）"
            client = EmbeddingClient(self._config.embedding, dimensions=self._config.embedding_dimensions)
            store = EmbeddingMemoryStore(client, path=self._data_dir / "memory" / "entries.jsonl")
            return store, f"向量检索 ({self._config.embedding.model})"
        return KeywordMemoryStore(), "关键词记忆（离线）"

    def _build_runtime(self) -> None:
        self._session_id = uuid.uuid4().hex[:12]
        backend_impl, self._backend_label = self._resolve_backend()
        mem_store, self._memory_label = self._resolve_memory_store()

        self.clock = RealTimeAsyncClock(start_ms=START_SIM_MS, speed=1.0, loop=self._loop)
        self.trace = TraceLog(wall_clock=lambda: int(time.time() * 1000))
        self.trace.open_sink(self._data_dir / "sessions" / f"{self._session_id}.jsonl")
        for listener in tuple(self._trace_listeners):
            self.trace.subscribe(listener)

        self.text_sensory = TextSensorySubsystem()
        vis_embedder = (
            EmbeddingClient(self._config.embedding, dimensions=self._config.embedding_dimensions)
            if self._config.embedding is not None
            else None
        )
        self.visual_sensory = VisualSensorySubsystem(embedder=vis_embedder)
        self.auditory_sensory = AuditorySensorySubsystem()
        self.archive = SqliteMarkdownArchiveStore(
            self._data_dir / "memory" / "archive.sqlite",
            self._data_dir / "memory" / "archive",
        )
        self.knowledge_graph = EntityKnowledgeGraph(
            path=self._data_dir / "memory" / "knowledge_graph.json"
        )
        is_llm_backend = isinstance(backend_impl, OpenAIStreamBackend) and self._config.llm is not None
        consolidator = (
            LLMConsolidator(self._config.llm)
            if is_llm_backend and self._config.llm is not None
            else RuleConsolidator()
        )
        self.memory = MemorySubsystem(
            mem_store,
            graph=self.knowledge_graph,
            consolidator=consolidator,
            archive=self.archive,
        )
        resolved_persona = (
            self._explicit_persona.strip()
            if self._explicit_persona is not None
            else load_persona_from_dir(self._data_dir, fallback_root=self._fallback_persona_root)
        )
        self._reality_state = self._merge_local_reality(self._reality_state)
        self.reasoning = ReasoningSubsystem(
            backend_impl,
            persona=resolved_persona,
            available_channels=self._available_channels,
            reality_state=self._reality_state,
        )

        scorer = None
        if isinstance(mem_store, EmbeddingMemoryStore) and self._config.embedding is not None:
            scorer = EmbeddingRelevanceScorer(
                EmbeddingClient(self._config.embedding, dimensions=self._config.embedding_dimensions)
            )
        judge = None
        intention_extractor = None
        policy_extractor = None
        conflict_judge = None
        if is_llm_backend and self._config.llm is not None:
            judge = LLMClosureJudge(self._config.llm)
            intention_extractor = LLMIntentionExtractor(self._config.llm)
            policy_extractor = LLMPolicyExtractor(self._config.llm)
            conflict_judge = LLMConflictJudge(self._config.llm)

        self.intention = IntentionSubsystem(
            scorer=scorer,
            judge=judge,
            extractor=intention_extractor,
        )
        self.policy = PolicySubsystem(
            scorer=scorer,
            extractor=policy_extractor,
            conflict_judge=conflict_judge,
            reality_state=self._reality_state,
            path=self._data_dir / "memory" / "policies.json",
            wall_clock=lambda: int(time.time() * 1000),
        )
        self.drive = DriveSubsystem(scorer=scorer, judge=judge)

        def _action_sink(text: str, meta: dict[str, Any]) -> None:
            self.trace.record("ACTION_OUTPUT", self.clock.now_ms(), {"text": text, **meta})
            for listener in tuple(self._action_listeners):
                try:
                    listener(text, dict(meta))
                except Exception as exc:
                    self.trace.record(
                        "SUBSYSTEM_ERROR",
                        self.clock.now_ms(),
                        {"source": "action_listener", "error": f"{type(exc).__name__}: {exc}"},
                    )

        def _tool_result_sink(tool_name: str, result_text: str, meta: dict[str, Any]) -> None:
            self.trace.record(
                "NOTE",
                self.clock.now_ms(),
                {"message": f"工具 [{tool_name}] 返回：{result_text[:120]}"},
            )
            self.text_sensory.ingest(
                f"（工具返回 · {tool_name}）{result_text}",
                stimulus_kind="tool",
                extra_payload={"reply_to": meta.get("focus_id", "")},
            )

        self.action = ActionSubsystem(sink=_action_sink, tool_result_sink=_tool_result_sink)

        clock_tool = ClockTool(sleep=self.clock.sleep)
        self.action.register_tool("clock", clock_tool.read)

        gmail_suite = GmailToolSuite(
            self._config,
            data_dir=self._data_dir,
            shared_gmail_dir=self._shared_gmail_dir,
        )
        self.action.register_tool("gmail_recent", gmail_suite.recent)
        self.action.register_tool("gmail_search", gmail_suite.search)
        self.action.register_tool("gmail_read", gmail_suite.read)
        self.action.register_tool("gmail_thread", gmail_suite.thread)
        self.action.register_tool("gmail_draft", gmail_suite.draft)
        self.action.register_tool("gmail_send", gmail_suite.send)

        web_suite = WebToolSuite(self._config.web, sleep=self.clock.sleep)
        self.action.register_tool("web_search", web_suite.search)
        self.action.register_tool("web_fetch", web_suite.fetch)

        calendar_suite = CalendarToolSuite(
            self._config,
            data_dir=self._data_dir,
            shared_gmail_dir=self._shared_gmail_dir,
            sleep=self.clock.sleep,
        )
        self.action.register_tool("calendar_upcoming", calendar_suite.upcoming)
        self.action.register_tool("calendar_add", calendar_suite.add)
        self.action.register_tool("calendar_done", calendar_suite.done)

        weather_tool = WeatherTool(self._config.weather, sleep=self.clock.sleep)
        self.action.register_tool("weather", weather_tool.query)
        self.action.register_tool("gaze", self.visual_sensory.handle_gaze_tool)

        self.container = UnconsciousContainer(
            self.clock,
            [
                self.text_sensory,
                self.visual_sensory,
                self.auditory_sensory,
                self.memory,
                self.reasoning,
                self.intention,
                self.policy,
                self.drive,
                self.action,
            ],
            params=ValveParams(),
            calibrator=WorldSyncCalibrator(),
            trace=self.trace,
        )

        # Surface any restored dormant policies in trace / Lab UI immediately.
        if self.policy.observe_envelopes(self.clock.now_ms()):
            self.container.request_evaluate()

        # Seed the default long-term drive matching the prototype starting state (lab mode).
        if self._seed_default_drive:
            self.drive.add("年底工作还没着落", last_fired_offset_ms=2 * 3_600_000)

        profile_part = f" · 档位={self._profile_name}" if self._profile_name else ""
        persona_part = f" · 人格=已加载({len(resolved_persona)}字)" if resolved_persona else ""
        self.trace.record(
            "NOTE",
            self.clock.now_ms(),
            {
                "message": (
                    f"实验台启动（session={self._session_id}）{profile_part}{persona_part} · "
                    f"推理流={self._backend_label} · 记忆={self._memory_label}"
                )
            },
        )

        self.env_track = RandomEnvTrack(
            self.clock,
            lambda txt: self.text_sensory.ingest(txt, stimulus_kind="env"),
            enabled=self._env_random_enabled,
        )

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def user_tracks_dir(self) -> Path:
        return self._data_dir / "tracks"

    def _cancel_tracks(self) -> None:
        for h in self._track_handles:
            h.cancel()
        self._track_handles.clear()
        self._track_refs.clear()

    def subscribe_trace(self, cb: Callable[[TraceRecord], None]) -> Callable[[], None]:
        self._trace_listeners.append(cb)
        unsub_current = self.trace.subscribe(cb)

        def _unsub() -> None:
            try:
                self._trace_listeners.remove(cb)
            except ValueError:
                pass
            unsub_current()

        return _unsub

    def subscribe_reset(self, cb: Callable[[], None]) -> Callable[[], None]:
        self._reset_listeners.append(cb)

        def _unsub() -> None:
            try:
                self._reset_listeners.remove(cb)
            except ValueError:
                pass

        return _unsub

    def subscribe_action_output(self, cb: Callable[[str, dict[str, Any]], None]) -> Callable[[], None]:
        self._action_listeners.append(cb)

        def _unsub() -> None:
            try:
                self._action_listeners.remove(cb)
            except ValueError:
                pass

        return _unsub

    @property
    def local_modalities(self) -> tuple[str, ...]:
        return tuple(self._local_modalities)

    @property
    def local_sensors(self) -> dict[str, str]:
        return dict(self._local_sensors)

    def _merge_local_reality(self, raw: Mapping[str, Any] | None) -> dict[str, Any]:
        merged: dict[str, Any] = dict(raw) if isinstance(raw, Mapping) else {}
        if self._local_modalities:
            mods: list[str] = []
            raw_mods = merged.get("modalities")
            if isinstance(raw_mods, (list, tuple)):
                for m in raw_mods:
                    cm = str(m or "").strip().lower()
                    if cm and cm not in mods:
                        mods.append(cm)
            for lm in self._local_modalities:
                if lm not in mods:
                    mods.append(lm)
            merged["modalities"] = mods
        if self._local_sensors:
            sensors = dict(merged.get("sensors")) if isinstance(merged.get("sensors"), Mapping) else {}
            for sid, desc in self._local_sensors.items():
                if sid not in sensors or (not sensors[sid] and desc):
                    sensors[sid] = desc
            merged["sensors"] = dict(sorted(sensors.items()))
        return merged

    def _push_reality_state(self) -> None:
        if hasattr(self, "reasoning") and hasattr(self.reasoning, "set_reality_state"):
            self.reasoning.set_reality_state(self._reality_state)
        if hasattr(self, "policy") and hasattr(self.policy, "set_reality_state"):
            self.policy.set_reality_state(self._reality_state)

    def register_local_sensor(
        self,
        sensor_id: str,
        description: str,
        *,
        modality: str = "vision",
    ) -> None:
        sid = str(sensor_id or "").strip().lower()
        mod = str(modality or "").strip().lower()
        if sid:
            self._local_sensors[sid] = str(description or "").strip()
        if mod and mod not in self._local_modalities:
            self._local_modalities.append(mod)
        self._reality_state = self._merge_local_reality(self._reality_state)
        self._push_reality_state()

    def unregister_local_sensor(
        self,
        sensor_id: str,
        *,
        modality: str | None = None,
    ) -> None:
        sid = str(sensor_id or "").strip().lower()
        removed_sensor = self._local_sensors.pop(sid, None)
        removed_mod = False
        if modality is not None:
            cm = str(modality or "").strip().lower()
            if cm in self._local_modalities:
                self._local_modalities.remove(cm)
                removed_mod = True
        if removed_sensor is not None or removed_mod:
            updated = dict(self._reality_state)
            if isinstance(updated.get("sensors"), Mapping):
                new_s = {k: v for k, v in updated["sensors"].items() if k != sid}
                if new_s:
                    updated["sensors"] = new_s
                else:
                    updated.pop("sensors", None)
            if removed_mod and isinstance(updated.get("modalities"), (list, tuple)):
                cm = str(modality or "").strip().lower()
                new_m = [m for m in updated["modalities"] if str(m or "").strip().lower() != cm]
                if new_m:
                    updated["modalities"] = new_m
                else:
                    updated.pop("modalities", None)
            self._reality_state = self._merge_local_reality(updated)
            self._push_reality_state()

    def set_available_channels(
        self,
        channels: Mapping[str, str] | None,
        *,
        reality_state: Mapping[str, Any] | None = None,
    ) -> None:
        normalized: dict[str, str] = {}
        if channels:
            for k, v in channels.items():
                ck = str(k or "").strip().lower()
                if ck:
                    normalized[ck] = str(v or "").strip()
        self._available_channels = normalized
        if reality_state is not None:
            self._reality_state = self._merge_local_reality(reality_state)
        elif self._local_modalities or self._local_sensors:
            self._reality_state = self._merge_local_reality(self._reality_state)
        self.reasoning.set_available_channels(self._available_channels)
        if reality_state is not None or self._local_modalities or self._local_sensors:
            self._push_reality_state()

    def state_snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self._session_id,
            "profile_name": self._profile_name,
            "has_persona": bool(self.reasoning.persona),
            "available_channels": dict(self._available_channels),
            "reality_state": dict(self._reality_state),
            "start_ms": START_SIM_MS,
            "now_ms": self.clock.now_ms(),
            "speed": self.clock.speed,
            "next_wake_ms": self.container.next_wake_ms,
            "next_event_ms": self.clock.next_event_ms(),
            "pending_events": self.clock.pending_count(),
            "broadcast_count": self.container.broadcast_count,
            "env_random_enabled": self.env_track.enabled,
            "backend_label": self._backend_label,
            "memory_label": self._memory_label,
            "params": {
                "u_floor": self.container.params.u_floor,
                "beta": self.container.params.beta,
                "theta_max": self.container.params.theta_max,
                "p_min": self.container.params.p_min,
            },
            "builtin_tracks": list_builtin_tracks(),
            "config": self._config.public(),
        }

    def clock_payload(self) -> dict[str, Any]:
        return {
            "type": "clock",
            "now_ms": self.clock.now_ms(),
            "speed": self.clock.speed,
            "next_wake_ms": self.container.next_wake_ms,
            "next_event_ms": self.clock.next_event_ms(),
            "pending_events": self.clock.pending_count(),
        }

    def _dispatch_track_event(self, ev: dict[str, Any]) -> None:
        ev_type = str(ev.get("type", "")).strip()
        text = str(ev.get("text", "")).strip()
        if ev_type == "dialog" and text:
            self.text_sensory.ingest(text, stimulus_kind="dialog")
        elif ev_type == "env" and text:
            self.text_sensory.ingest(text, stimulus_kind="env")
        elif ev_type == "work_error" and text:
            self.text_sensory.ingest(text, stimulus_kind="work")
        elif ev_type == "intention" and text:
            cue = ev.get("cue")
            env = self.intention.add(text, cue=str(cue) if cue else None)
            ref = str(ev.get("ref") or "").strip()
            if ref:
                self._track_refs[ref] = env.signal_id
        elif ev_type == "drive" and text:
            offset = int(ev.get("last_fired_offset_ms", 0))
            env = self.drive.add(text, last_fired_offset_ms=offset)
            ref = str(ev.get("ref") or "").strip()
            if ref:
                self._track_refs[ref] = env.signal_id
        elif ev_type == "memory" and text:
            self.memory.add_memory(text)
        elif ev_type == "close":
            target_ref = str(ev.get("target_ref") or "").strip()
            sid = ""
            if target_ref:
                sid = self._track_refs.get(target_ref, "")
                if not sid:
                    self.trace.record(
                        "NOTE",
                        self.clock.now_ms(),
                        {"message": f"轨道 close 未找到引用 ref：{target_ref}"},
                    )
                    return
            else:
                sid = str(ev.get("signal_id") or "").strip()
            if sid:
                self._close_signal(sid)

    def _apply_track_settings(self, settings: dict[str, Any] | None) -> list[str]:
        if not settings:
            return []
        applied: list[str] = []
        if "env_random" in settings and settings["env_random"] is not None:
            enabled = bool(settings["env_random"])
            self._env_random_enabled = enabled
            self.env_track.set_enabled(enabled)
            applied.append(f"env_random={enabled}")
        p_raw = settings.get("params")
        if isinstance(p_raw, dict) and p_raw:
            cur = self.container.params
            u_floor = float(p_raw.get("u_floor", cur.u_floor))
            beta = float(p_raw.get("beta", cur.beta))
            self.container.set_params(
                ValveParams(u_floor=u_floor, beta=beta, theta_max=cur.theta_max, p_min=cur.p_min)
            )
            parts = []
            if "u_floor" in p_raw:
                parts.append(f"u_floor={u_floor:.2f}")
            if "beta" in p_raw:
                parts.append(f"beta={beta:.2f}")
            if parts:
                applied.append(", ".join(parts))
        return applied

    def _load_validated_track(self, raw_track: dict[str, Any], *, prefix: str) -> dict[str, Any]:
        normalized, errors = validate_track(raw_track)
        if errors:
            return {"ok": False, "error": errors[0], "errors": errors}
        self._cancel_tracks()
        applied = self._apply_track_settings(normalized.get("settings"))
        loaded_at_ms = self.clock.now_ms()
        name = str(normalized.get("name", "未命名轨道"))
        suffix = f"（实验条件：{'; '.join(applied)}）" if applied else ""
        self.trace.record("NOTE", loaded_at_ms, {"message": f"{prefix}{name}{suffix}"})
        handles = schedule_track(normalized, self.clock, self._dispatch_track_event)
        self._track_handles.extend(handles)
        duration_ms = max((int(ev["at"]) for ev in normalized["events"]), default=0)
        return {
            "ok": True,
            "name": name,
            "scheduled": len(handles),
            "event_count": len(normalized["events"]),
            "loaded_at_ms": loaded_at_ms,
            "duration_ms": duration_ms,
            "applied_settings": applied,
        }

    def _close_signal(self, signal_id: str) -> bool:
        if signal_id.startswith("intention:"):
            return self.intention.close(signal_id)
        if signal_id.startswith("policy:"):
            return self.policy.close(signal_id)
        if signal_id.startswith("drive:"):
            return self.drive.close(signal_id)
        return self.intention.close(signal_id) or self.policy.close(signal_id) or self.drive.close(signal_id)

    def publish_endpoint(
        self,
        *,
        host: str,
        port: int,
        lab_url: str,
        gateway_url: str,
    ) -> None:
        self._endpoint_info = {
            "host": str(host),
            "port": int(port),
            "lab_url": str(lab_url),
            "gateway_url": str(gateway_url),
        }
        self._sync_brain_info()

    def _sync_brain_info(self) -> None:
        if self._brain_lock is None or self._endpoint_info is None:
            return
        self._brain_lock.write_info(
            {
                "pid": os.getpid(),
                "profile_name": self._profile_name,
                "session_id": self._session_id,
                **self._endpoint_info,
            }
        )

    def reset(self) -> dict[str, Any]:
        self._cancel_tracks()
        self.env_track.cancel()
        self.archive.close()
        self.clock.close()
        self.trace.close_sink()
        self._build_runtime()
        self._sync_brain_info()
        for cb in tuple(self._reset_listeners):
            cb()
        return {"ok": True, "state": self.state_snapshot()}

    def switch_data_dir(
        self,
        data_dir: str | Path,
        *,
        profile_name: str | None = None,
        env_random: bool | None = None,
        seed_default_drive: bool | None = None,
    ) -> dict[str, Any]:
        new_dir = Path(data_dir)
        new_prof = (str(profile_name).strip() or None) if profile_name else None
        if os.path.normcase(str(new_dir.resolve())) != os.path.normcase(str(self._data_dir.resolve())):
            # Acquire target lock BEFORE releasing current lock so a collision leaves current session intact.
            new_lock = BrainInstanceLock.acquire(new_dir, profile_name=new_prof)
            if self._brain_lock is not None:
                self._brain_lock.release()
            self._brain_lock = new_lock
        self._data_dir = new_dir
        self._profile_name = new_prof
        if env_random is not None:
            self._env_random_enabled = bool(env_random)
        if seed_default_drive is not None:
            self._seed_default_drive = bool(seed_default_drive)
        if self._env_path is not None:
            self._config = LabConfig.load(self._env_path, profile_dir=self._data_dir)
        return self.reset()

    def handle_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        action = str(cmd.get("cmd", "")).strip()
        try:
            if action == "dialog":
                text = str(cmd.get("text", "")).strip()
                if not text:
                    return {"ok": False, "error": "对话内容不能为空"}
                origin = str(cmd.get("origin", "")).strip() or None
                env = self.text_sensory.ingest(text, stimulus_kind="dialog", origin=origin)
                return {"ok": True, "signal_id": env.signal_id}

            if action == "env":
                text = str(cmd.get("text", "")).strip()
                if not text:
                    return {"ok": False, "error": "环境事件不能为空"}
                origin = str(cmd.get("origin", "")).strip() or None
                env = self.text_sensory.ingest(text, stimulus_kind="env", origin=origin)
                return {"ok": True, "signal_id": env.signal_id}

            if action == "visual":
                text = str(cmd.get("text", "")).strip()
                if not text:
                    return {"ok": False, "error": "视觉事件不能为空"}
                origin = str(cmd.get("origin", "")).strip() or None
                env = self.visual_sensory.ingest(text, origin=origin)
                return {"ok": True, "signal_id": env.signal_id}

            if action == "audio":
                text = str(cmd.get("text", "")).strip()
                if not text:
                    return {"ok": False, "error": "听觉事件不能为空"}
                origin = str(cmd.get("origin", "")).strip() or None
                emotion_hint = str(cmd.get("emotion_hint", "")).strip() or None
                env = self.auditory_sensory.ingest(text, origin=origin, emotion_hint=emotion_hint)
                return {"ok": True, "signal_id": env.signal_id}

            if action == "work_error":
                text = str(cmd.get("text", "工作区报错：构建任务失败，退出码 1（找不到配置文件）")).strip()
                env = self.text_sensory.ingest(text, stimulus_kind="work")
                return {"ok": True, "signal_id": env.signal_id}

            if action == "add_intention":
                text = str(cmd.get("text", "")).strip()
                if not text:
                    return {"ok": False, "error": "临时意图不能为空"}
                cue = str(cmd.get("cue", "")).strip() or None
                env = self.intention.add(text, cue=cue)
                return {"ok": True, "signal_id": env.signal_id}

            if action == "refresh_intention":
                sid = str(cmd.get("signal_id", "")).strip()
                ok = self.intention.refresh(sid)
                return {"ok": ok, "error": None if ok else "未找到可推进的临时意图"}

            if action == "close_signal":
                sid = str(cmd.get("signal_id", "")).strip()
                ok = self._close_signal(sid)
                return {"ok": ok, "error": None if ok else "未找到可闭合的信号"}

            if action == "add_drive":
                text = str(cmd.get("text", "")).strip()
                if not text:
                    return {"ok": False, "error": "长期关切不能为空"}
                offset = int(cmd.get("last_fired_offset_ms", 0))
                env = self.drive.add(text, last_fired_offset_ms=offset)
                return {"ok": True, "signal_id": env.signal_id}

            if action == "add_policy":
                rule = str(cmd.get("rule") or cmd.get("text") or "").strip()
                if not rule:
                    return {"ok": False, "error": "行为准则不能为空"}
                scope_ch = str(cmd.get("scope_channel") or "").strip() or None
                scope_type = str(cmd.get("scope_type") or "").strip() or None
                action_ban = str(cmd.get("action_ban") or ("speak" if (scope_ch or scope_type) else "general")).strip()
                kind = str(cmd.get("kind") or "constraint").strip()
                env = self.policy.add(
                    rule,
                    scope_channel=scope_ch,
                    scope_type=scope_type,
                    action_ban=action_ban,
                    kind=kind,
                )
                return {"ok": True, "signal_id": env.signal_id}

            if action == "add_memory":
                text = str(cmd.get("text", "")).strip()
                if not text:
                    return {"ok": False, "error": "记忆文本不能为空"}
                now_ms = self.clock.now_ms()

                async def _seed_archive() -> None:
                    arc_id = await self.archive.write_memo(
                        text,
                        created_ms=now_ms,
                        meta={"source": "lab_seed"},
                    )
                    self.memory.add_memory(text, meta={"source": "lab_seed", "archive_id": arc_id})

                self.clock.spawn(_seed_archive())
                self.trace.record("NOTE", now_ms, {"message": f"已注入记忆：{text}"})
                return {"ok": True}

            if action == "set_params":
                p = self.container.params
                u_floor = max(0.01, min(0.60, float(cmd.get("u_floor", p.u_floor))))
                beta = max(0.0, min(1.0, float(cmd.get("beta", p.beta))))
                self.container.set_params(
                    ValveParams(u_floor=u_floor, beta=beta, theta_max=p.theta_max, p_min=p.p_min)
                )
                return {"ok": True, "u_floor": u_floor, "beta": beta}

            if action == "set_speed":
                speed = max(0.0, min(3600.0, float(cmd.get("speed", 1.0))))
                self.clock.set_speed(speed)
                return {"ok": True, "speed": self.clock.speed}

            if action == "skip_to_next":
                next_ms = self.clock.next_event_ms()
                if next_ms is None:
                    return {"ok": True, "idle": True, "now_ms": self.clock.now_ms()}
                target = max(self.clock.now_ms(), next_ms - 2000)
                if target > self.clock.now_ms():
                    self.clock.skip_to(target)
                elif next_ms > self.clock.now_ms():
                    self.clock.skip_to(next_ms)
                self.clock.set_speed(1.0)
                return {
                    "ok": True,
                    "idle": False,
                    "now_ms": self.clock.now_ms(),
                    "target_ms": target,
                    "speed": self.clock.speed,
                }

            if action == "set_env_random":
                enabled = bool(cmd.get("enabled", True))
                self._env_random_enabled = enabled
                self.env_track.set_enabled(enabled)
                return {"ok": True, "enabled": enabled}

            if action == "load_track":
                track = cmd.get("track")
                if not isinstance(track, dict):
                    return {"ok": False, "error": "track 字段必须是 JSON 对象"}
                return self._load_validated_track(track, prefix="已加载轨道：")

            if action == "load_builtin_track":
                name = str(cmd.get("name", "")).strip()
                track = load_builtin_track(name)
                return self._load_validated_track(track, prefix="已加载内置轨道：")

            if action == "set_persona":
                raw_text = str(cmd.get("text", "")).strip()
                if len(raw_text) > MAX_PERSONA_CHARS:
                    return {"ok": False, "error": f"人格提示词不能超过 {MAX_PERSONA_CHARS} 字"}
                self.reasoning.set_persona(raw_text)
                if bool(cmd.get("persist", True)):
                    target = self._data_dir / PERSONA_FILENAME
                    if raw_text:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tmp = target.with_suffix(target.suffix + ".tmp")
                        tmp.write_text(f"{raw_text}\n", encoding="utf-8")
                        tmp.replace(target)
                    elif target.is_file():
                        target.unlink()
                msg = f"已更新当前人格设定（{len(raw_text)} 字）" if raw_text else "已清空当前人格设定"
                self.trace.record("NOTE", self.clock.now_ms(), {"message": msg})
                return {"ok": True, "has_persona": bool(raw_text), "length": len(raw_text)}

            if action == "reset":
                return self.reset()

            return {"ok": False, "error": f"未知命令：{action}"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def close(self) -> None:
        try:
            self._cancel_tracks()
            self.env_track.cancel()
            self.archive.close()
            self.clock.close()
            self.trace.close_sink()
        finally:
            if self._brain_lock is not None:
                self._brain_lock.release()
                self._brain_lock = None
