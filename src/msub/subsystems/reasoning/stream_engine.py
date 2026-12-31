"""ReasoningSubsystem: IDLE/STREAMING state machine with inline interrupt splicing."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from msub.contracts.clock import CancelHandle, RuntimeContext
from msub.contracts.media import DEFAULT_PERCEPT_REGISTRY, PerceptRegistry
from msub.contracts.signals import BroadcastPacket, SignalEnvelope, SignalKind
from msub.core.dynamics import P_MIN
from msub.subsystems.base import BaseSubsystem
from msub.subsystems.reasoning.backends import ReasoningBackend
from msub.subsystems.reasoning.clause_parser import Clause, ClauseParser
from msub.subsystems.reasoning.context_pruner import ContextPruner
from msub.subsystems.reasoning.working_memory import WorkingMemoryBuffer

DEFAULT_VOLITION_GATE_TAU_R_MS = 1150.0
DEFAULT_STARTUP_LATENCY_MS = 250


class ReasoningSubsystem(BaseSubsystem):
    """In-stage streaming autoregressive reasoning module."""

    def __init__(
        self,
        backend: ReasoningBackend,
        *,
        max_clauses_per_generation: int = 6,
        p_min: float = P_MIN,
        name: str = "reasoning",
        persona: str | None = None,
        available_channels: Mapping[str, str] | None = None,
        reality_state: Mapping[str, Any] | None = None,
        volition_gate_tau_r_ms: float = DEFAULT_VOLITION_GATE_TAU_R_MS,
        startup_latency_ms: int = DEFAULT_STARTUP_LATENCY_MS,
        wake_urgency_floor: float = 0.60,
        percept_registry: PerceptRegistry = DEFAULT_PERCEPT_REGISTRY,
    ) -> None:
        super().__init__(name, p_min=p_min)
        self._backend = backend
        # Engineering length bound to prevent runaway single generations (not a theory rule).
        self._max_clauses = max(1, int(max_clauses_per_generation))
        self._volition_gate_tau_r_ms = max(0.0, float(volition_gate_tau_r_ms))
        self._startup_latency_ms = max(0, int(startup_latency_ms))
        self._wake_urgency_floor = max(0.0, min(1.0, float(wake_urgency_floor)))
        self._pruner = ContextPruner(
            p_min=p_min,
            own_source=name,
            persona=persona,
            available_channels=available_channels,
            reality_state=reality_state,
            percept_registry=percept_registry,
        )
        self._working_memory = WorkingMemoryBuffer()
        self._pending_volitions: dict[str, SignalEnvelope] = {}
        self._is_pending_start: bool = False
        self._startup_handle: CancelHandle | None = None
        self._pending_wait_id: int = 0
        self._pending_packet: BroadcastPacket | None = None
        self._pending_rebound_env: SignalEnvelope | None = None
        self._pending_withdrawn: list[SignalEnvelope] = []
        self._pending_reply_to: str = ""
        self._is_streaming: bool = False
        self._task_handle: CancelHandle | None = None
        self._active_agen: Any = None
        self._raw_prefix: str = ""
        self._gen_seq: int = 0
        self._active_gen_id: int = 0
        self._in_flight_open_env: SignalEnvelope | None = None
        self._awaiting_sample_open_env: SignalEnvelope | None = None
        self._awaiting_sample_reply_to: str = ""
        self.trace: Any = None

    @property
    def is_streaming(self) -> bool:
        return self._is_streaming

    @property
    def is_pending_start(self) -> bool:
        return self._is_pending_start

    @property
    def persona(self) -> str:
        return self._pruner.persona

    def set_persona(self, persona: str | None) -> None:
        self._pruner.set_persona(persona)

    @property
    def available_channels(self) -> dict[str, str]:
        return self._pruner.available_channels

    def set_available_channels(self, channels: Mapping[str, str] | None) -> None:
        self._pruner.set_available_channels(channels)

    @property
    def reality_state(self) -> dict[str, Any]:
        return self._pruner.reality_state

    def set_reality_state(self, state: Mapping[str, Any] | None) -> None:
        self._pruner.set_reality_state(state)

    @property
    def working_memory(self) -> WorkingMemoryBuffer:
        return self._working_memory

    def clear_working_memory(self) -> None:
        self._working_memory.clear()
        self._awaiting_sample_open_env = None
        self._awaiting_sample_reply_to = ""

    def _withdraw_pending_volitions(
        self,
        *,
        reason_focus_id: str,
        ctx: RuntimeContext,
    ) -> list[SignalEnvelope]:
        if not self._pending_volitions:
            return []
        now = ctx.now_ms()
        withdrawn: list[SignalEnvelope] = []
        for sid, p_env in list(self._pending_volitions.items()):
            self._pending_volitions.pop(sid, None)
            live_env = self._store.get(sid)
            if live_env is None:
                continue
            if live_env.kappa > 0.0 and live_env.fired_count < 2:
                live_env.kappa = 0.0
                new_payload = dict(live_env.payload) if isinstance(live_env.payload, dict) else {}
                new_payload["withdrawn"] = True
                new_payload["interrupted_by"] = reason_focus_id
                live_env.payload = new_payload
                self._working_memory.mark_volition_withdrawn(sid, now)
                withdrawn.append(live_env)
        if withdrawn:
            ctx.notify_signal_changed()
        return withdrawn

    def _handle_own_volition_broadcast(self, packet: BroadcastPacket, ctx: RuntimeContext) -> bool:
        """Handle both crossings of our own two-stage VOLITION without self-looping.

        Returns True when the packet was consumed as an own VOLITION broadcast.
        """
        focus = packet.focus
        if focus.source != self._name or focus.kind != SignalKind.VOLITION:
            return False
        if focus.fired_count >= 2:
            self._pending_volitions.pop(focus.signal_id, None)
            env = self._store.get(focus.signal_id)
            if env is not None and env.kappa > 0.0:
                env.kappa = 0.0
                ctx.notify_signal_changed()
        return True

    def _should_respond(self, packet: BroadcastPacket) -> tuple[bool, SignalEnvelope | None]:
        focus = packet.focus
        if focus.source != self._name:
            # Stage-vs-Reasoning decoupling (INV-4 / INV-5):
            # Only urgent focus, policy reminders, unclosed focus, or active generation wake LLM.
            if (
                packet.focus_urgency_u >= self._wake_urgency_floor
                or focus.kind == SignalKind.POLICY_SIGNAL
                or focus.is_unclosed
                or self._is_streaming
                or self._is_pending_start
                or bool(self._pending_volitions)
            ):
                return True, None
            return False, None
        # Own signal: ignore closed thoughts and all volitions; respond only to open-thought rebound.
        if focus.kind != SignalKind.THOUGHT:
            return False, None
        env = self._store.get(focus.signal_id)
        if env is not None and env.kappa > 0.0 and env.fired_count >= 2:
            return True, env
        return False, None

    def _clear_pending_start(self) -> None:
        if self._startup_handle is not None:
            self._startup_handle.cancel()
            self._startup_handle = None
        self._pending_wait_id += 1
        self._is_pending_start = False
        self._pending_packet = None
        self._pending_rebound_env = None
        self._pending_withdrawn = []
        self._pending_reply_to = ""

    def _schedule_start(
        self,
        packet: BroadcastPacket,
        ctx: RuntimeContext,
        *,
        rebound_env: SignalEnvelope | None,
        just_withdrawn: list[SignalEnvelope],
    ) -> None:
        # Cancel any unlaunched latency wait cleanly (no STREAM_INTERRUPTED since no token started).
        if self._startup_handle is not None:
            self._startup_handle.cancel()
            self._startup_handle = None

        self._pending_packet = packet
        if rebound_env is not None:
            self._pending_rebound_env = rebound_env
        if just_withdrawn:
            seen_wd = {e.signal_id for e in self._pending_withdrawn}
            for env in just_withdrawn:
                if env.signal_id not in seen_wd:
                    self._pending_withdrawn.append(env)
                    seen_wd.add(env.signal_id)

        stage_ids = {item.signal_id for item in packet.stage}
        if packet.focus.kind == SignalKind.SENSORY_ONSET:
            stim_kind = str(packet.focus.payload.get("stimulus_kind") or "").strip().lower()
            keep_existing = (
                bool(self._pending_reply_to)
                and self._pending_reply_to in stage_ids
                and stim_kind != "dialog"
            )
            if not keep_existing:
                self._pending_reply_to = packet.focus.signal_id
        elif packet.focus.kind == SignalKind.MEMORY_ECHO and self._pending_reply_to:
            if self._pending_reply_to not in stage_ids:
                self._pending_reply_to = ""
        else:
            self._pending_reply_to = ""

        self._pending_wait_id += 1
        wait_id = self._pending_wait_id
        self._is_pending_start = True

        async def _wait_and_start() -> None:
            await ctx.sleep(self._startup_latency_ms)
            if self._pending_wait_id != wait_id or self._is_streaming:
                return
            pkt = self._pending_packet
            rb = self._pending_rebound_env
            wd = list(self._pending_withdrawn)
            rep = self._pending_reply_to
            self._startup_handle = None
            self._is_pending_start = False
            self._pending_packet = None
            self._pending_rebound_env = None
            self._pending_withdrawn = []
            self._pending_reply_to = ""
            if pkt is None:
                return
            self._start_generation(
                pkt,
                ctx,
                interrupted_prefix=None,
                rebound_env=rb,
                just_withdrawn=wd,
                reply_to_override=rep,
            )

        self._startup_handle = ctx.spawn(_wait_and_start())

    def on_broadcast(self, packet: BroadcastPacket, ctx: RuntimeContext) -> None:
        self._working_memory.record_broadcast(packet, ctx.now_ms())
        if self._handle_own_volition_broadcast(packet, ctx):
            return
        respond, rebound_env = self._should_respond(packet)
        if not respond:
            return
        just_withdrawn: list[SignalEnvelope] = []
        if packet.focus.source != self._name:
            just_withdrawn = self._withdraw_pending_volitions(
                reason_focus_id=packet.focus.signal_id,
                ctx=ctx,
            )
        if self._startup_latency_ms > 0:
            self._schedule_start(
                packet,
                ctx,
                rebound_env=rebound_env,
                just_withdrawn=just_withdrawn,
            )
            return
        self._start_generation(
            packet,
            ctx,
            interrupted_prefix=None,
            rebound_env=rebound_env,
            just_withdrawn=just_withdrawn,
        )

    def on_interrupt_broadcast(self, packet: BroadcastPacket, ctx: RuntimeContext) -> None:
        self._working_memory.record_broadcast(packet, ctx.now_ms())
        if self._handle_own_volition_broadcast(packet, ctx):
            return
        respond, rebound_env = self._should_respond(packet)
        if not respond:
            return

        self._clear_pending_start()

        just_withdrawn: list[SignalEnvelope] = []
        if packet.focus.source != self._name:
            just_withdrawn = self._withdraw_pending_volitions(
                reason_focus_id=packet.focus.signal_id,
                ctx=ctx,
            )

        prefix = self._raw_prefix
        old_agen = self._active_agen
        in_flight_open = self._in_flight_open_env
        if self._task_handle is not None:
            self._task_handle.cancel()
            self._task_handle = None
        self._active_agen = None
        self._is_streaming = False
        self._in_flight_open_env = None

        if old_agen is not None:
            async def _close_old() -> None:
                try:
                    await old_agen.aclose()
                except Exception:
                    pass

            ctx.spawn(_close_old())

        if self.trace is not None:
            self.trace.record(
                "STREAM_INTERRUPTED",
                ctx.now_ms(),
                {
                    "focus_id": packet.focus.signal_id,
                    "focus_text": str(packet.focus.payload.get("text", "")),
                    "prefix_len": len(prefix),
                    "prefix": prefix,
                },
            )

        # Only hand off an open env from the interrupted stream if we are catching a rebound
        # or splicing directly onto that same in-flight generation; never clear unrelated open envs.
        carry_env = rebound_env if rebound_env is not None else in_flight_open
        self._start_generation(
            packet,
            ctx,
            interrupted_prefix=prefix or None,
            rebound_env=carry_env,
            just_withdrawn=just_withdrawn,
        )

    def _emit_clause(
        self,
        clause: Clause,
        *,
        reply_to: str,
        gen_id: int,
        ctx: RuntimeContext,
    ) -> SignalEnvelope:
        payload: dict[str, Any] = {
            "text": clause.text,
            "open": bool(clause.is_open),
            "reply_to": reply_to,
            "gen_id": gen_id,
        }
        if clause.kind == "volition":
            if clause.tool:
                payload["tool"] = clause.tool
            if clause.channel:
                payload["channel"] = clause.channel
            if clause.emotion:
                payload["emotion"] = clause.emotion
            use_gate = (not clause.tool) and self._volition_gate_tau_r_ms > 0.0
            if use_gate:
                # Continuous absolute refractory + relative recovery keeps brake window tight
                # (~0.89s empty to ~1.47s saturated at default 1150ms) and deadlock-free.
                abs_refractory_ms = max(1, int(round(self._volition_gate_tau_r_ms * (750.0 / 1150.0))))
                rel_tau_r_ms = max(50.0, self._volition_gate_tau_r_ms * (402.5 / 1150.0))
                gate_tau_kappa = max(30_000.0, self._volition_gate_tau_r_ms * 26.0)
                env = self.emit(
                    SignalKind.VOLITION,
                    payload,
                    p0=0.80,
                    u0=0.82,
                    tau_p_ms=20_000.0,
                    tau_r_ms=rel_tau_r_ms,
                    kappa=0.98,
                    tau_kappa_ms=gate_tau_kappa,
                    min_refire_interval_ms=abs_refractory_ms,
                    notify=False,
                )
                self._pending_volitions[env.signal_id] = env
                ctx.notify_signal_changed()
                return env
            if clause.tool:
                return self.emit(
                    SignalKind.VOLITION,
                    payload,
                    p0=0.35,
                    u0=0.82,
                    tau_p_ms=2_500.0,
                    tau_r_ms=3_000.0,
                    kappa=0.0,
                )
            return self.emit(
                SignalKind.VOLITION,
                payload,
                p0=0.80,
                u0=0.82,
                tau_p_ms=20_000.0,
                tau_r_ms=3_000.0,
                kappa=0.0,
            )
        return self.emit(
            SignalKind.THOUGHT,
            payload,
            p0=0.80,
            u0=0.45,
            tau_p_ms=30_000.0,
            tau_r_ms=3_000.0,
            kappa=0.50 if clause.is_open else 0.0,
            tau_kappa_ms=None if clause.is_open else 3_500.0,
        )

    def _start_generation(
        self,
        packet: BroadcastPacket,
        ctx: RuntimeContext,
        *,
        interrupted_prefix: str | None,
        rebound_env: SignalEnvelope | None = None,
        just_withdrawn: list[SignalEnvelope] | None = None,
        reply_to_override: str = "",
    ) -> None:
        self._gen_seq += 1
        gen_id = self._gen_seq
        self._active_gen_id = gen_id
        self._raw_prefix = ""
        self._is_streaming = True
        self._in_flight_open_env = None

        own_live = self._store.list_live(ctx.now_ms())
        started_ms = ctx.now_ms()
        stage_version, sampled_stage = ctx.sample_stage()
        if sampled_stage:
            eff_focus = next(
                (item for item in sampled_stage if item.signal_id == packet.focus.signal_id),
                packet.focus,
            )
            eff_packet = replace(packet, focus=eff_focus, stage=sampled_stage)
        else:
            eff_packet = packet

        external_items = [
            item for item in eff_packet.stage
            if item.source != self._name and item.signal_id != eff_packet.focus.signal_id
        ]
        external_stage_count = len(external_items)
        companion_count = sum(1 for item in external_items if item.anchor_id is not None)
        companion_ratio = (
            round(companion_count / external_stage_count, 4)
            if external_stage_count > 0
            else 0.0
        )

        request = self._pruner.build(
            own_live,
            eff_packet,
            started_ms,
            sleep=ctx.sleep,
            interrupted_prefix=interrupted_prefix,
            working_memory=self._working_memory,
            just_withdrawn=just_withdrawn,
        )
        parser = ClauseParser()
        reply_to = reply_to_override or eff_packet.focus.signal_id
        if (
            not reply_to_override
            and self._awaiting_sample_reply_to
            and eff_packet.focus.kind == SignalKind.SENSORY_ONSET
            and str(eff_packet.focus.payload.get("stimulus_kind") or "").strip().lower() != "dialog"
        ):
            reply_to = self._awaiting_sample_reply_to

        self._record_trace(
            "DIAG_LLM_CONTEXT",
            started_ms,
            {
                "gen_id": gen_id,
                "trigger_broadcast_id": int(eff_packet.broadcast_id),
                "stage_version": int(stage_version),
                "companion_count": companion_count,
                "external_stage_count": external_stage_count,
                "companion_ratio": companion_ratio,
                "focus_id": eff_packet.focus.signal_id,
                "focus_kind": eff_packet.focus.kind.value,
                "reply_to": reply_to,
                "stage_ids": [item.signal_id for item in eff_packet.stage],
                "interrupted_prefix": interrupted_prefix,
                "withdrawn_ids": [e.signal_id for e in (just_withdrawn or ())],
                "messages": [
                    {"role": str(m.get("role", "")), "content": str(m.get("content", ""))[:32000]}
                    for m in request.messages
                ],
            },
        )

        async def _run() -> None:
            emitted = 0
            got_generator_exit = False
            first_chunk_ms: int | None = None
            local_raw: list[str] = []
            stream_error: str | None = None
            baton_env: SignalEnvelope | None = rebound_env
            last_thought_env: SignalEnvelope | None = None
            if baton_env is None and self._awaiting_sample_open_env is not None:
                live_wait = self._store.get(self._awaiting_sample_open_env.signal_id)
                if live_wait is not None and live_wait.kappa > 0.0:
                    baton_env = live_wait
            agen = self._backend.stream(request)
            self._active_agen = agen

            def _handle_clause(clause: Clause) -> None:
                nonlocal baton_env, last_thought_env, emitted
                is_sampling_tool = clause.kind == "volition" and bool(clause.tool)
                # Deferred baton-pass: keep open thought alive across active-sensing tool calls;
                # close it only when a non-tool conclusion/followup clause arrives.
                if not is_sampling_tool and baton_env is not None and baton_env.kappa > 0.0:
                    baton_env.kappa = 0.0
                    if baton_env.last_fired_ms is None:
                        baton_env.u0 = 0.0
                    if (
                        self._awaiting_sample_open_env is not None
                        and self._awaiting_sample_open_env.signal_id == baton_env.signal_id
                    ):
                        self._awaiting_sample_open_env = None
                        self._awaiting_sample_reply_to = ""
                    ctx.notify_signal_changed()
                new_env = self._emit_clause(clause, reply_to=reply_to, gen_id=gen_id, ctx=ctx)
                if clause.kind != "volition":
                    last_thought_env = new_env
                if clause.kind != "volition" and clause.is_open:
                    baton_env = new_env
                    if self._active_gen_id == gen_id:
                        self._in_flight_open_env = new_env
                elif is_sampling_tool:
                    target_open = (
                        baton_env
                        if (baton_env is not None and baton_env.kappa > 0.0)
                        else last_thought_env
                    )
                    if target_open is not None:
                        if target_open.kappa <= 0.0:
                            target_open.kappa = 0.50
                            target_open.tau_kappa_ms = None
                            new_p = dict(target_open.payload) if isinstance(target_open.payload, dict) else {}
                            new_p["open"] = True
                            target_open.payload = new_p
                            ctx.notify_signal_changed()
                        baton_env = target_open
                        self._awaiting_sample_open_env = target_open
                        if reply_to:
                            self._awaiting_sample_reply_to = reply_to
                else:
                    baton_env = None
                    if self._active_gen_id == gen_id:
                        self._in_flight_open_env = None
                emitted += 1

            try:
                async for chunk in agen:
                    if self._active_gen_id != gen_id:
                        break
                    if not chunk:
                        continue
                    if first_chunk_ms is None:
                        first_chunk_ms = ctx.now_ms()
                    local_raw.append(chunk)
                    self._raw_prefix += chunk
                    for clause in parser.feed(chunk):
                        if emitted >= self._max_clauses:
                            break
                        _handle_clause(clause)
                    if emitted >= self._max_clauses:
                        break

                if self._active_gen_id == gen_id and emitted < self._max_clauses:
                    for clause in parser.flush():
                        if emitted >= self._max_clauses:
                            break
                        _handle_clause(clause)
            except GeneratorExit:
                got_generator_exit = True
                raise
            except Exception as exc:
                stream_error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                if not got_generator_exit:
                    try:
                        await agen.aclose()
                    except Exception:
                        pass
                ended_ms = ctx.now_ms()
                self._record_trace(
                    "DIAG_LLM_COMPLETE",
                    ended_ms,
                    {
                        "gen_id": gen_id,
                        "trigger_broadcast_id": int(packet.broadcast_id),
                        "focus_id": packet.focus.signal_id,
                        "started_ms": started_ms,
                        "first_chunk_ms": first_chunk_ms,
                        "ended_ms": ended_ms,
                        "emitted_clauses": emitted,
                        "interrupted": bool(self._active_gen_id != gen_id or got_generator_exit),
                        "error": stream_error,
                        "raw_output": "".join(local_raw)[:32000],
                    },
                )
                if self._active_gen_id == gen_id:
                    self._active_agen = None
                    self._task_handle = None
                    self._is_streaming = False
                    self._in_flight_open_env = None

        self._task_handle = ctx.spawn(_run())
