"""UnconsciousContainer: main event-driven zero-polling runtime loop (dynamics v2)."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine, Sequence
from typing import Any

from msub.contracts.clock import CancelHandle
from msub.contracts.signals import BroadcastPacket, SignalEnvelope, SignalKind, StageItemSnapshot
from msub.contracts.subsystem import IdentityCalibrator, PreValveCalibrator, Subsystem
from msub.core.dynamics import (
    DYNAMICS_VERSION,
    ValveParams,
    eff_tau_u,
    find_next_crossing,
    kappa_at,
    raw_presence,
    resolve_root_env,
    urgency,
    vitality,
)
from msub.core.trace import TraceLog, envelope_state_dict
from msub.core.valve import CompetitionValve, StageSampler

_MAX_EVAL_ITERATIONS = 64


class _ContainerContext:
    """RuntimeContext adapter bound to a specific UnconsciousContainer."""

    def __init__(self, container: UnconsciousContainer, clock: Any) -> None:
        self._container = container
        self._clock = clock

    def now_ms(self) -> int:
        return self._clock.now_ms()

    def schedule_at(self, target_ms: int, callback: Callable[[], None]) -> CancelHandle:
        return self._clock.schedule_at(target_ms, callback)

    def notify_signal_changed(self) -> None:
        self._container.request_evaluate()

    def sample_stage(self) -> tuple[int, tuple[StageItemSnapshot, ...]]:
        return self._container.sample_stage()

    def spawn(self, coro: Coroutine[Any, Any, Any]) -> CancelHandle:
        return self._clock.spawn(coro)

    def sleep(self, ms: int) -> Awaitable[None]:
        return self._clock.sleep(ms)


class UnconsciousContainer:
    """Decentralized unconscious container hosting peer async subsystems."""

    def __init__(
        self,
        clock: Any,
        subsystems: Sequence[Subsystem],
        params: ValveParams = ValveParams(),
        calibrator: PreValveCalibrator | None = None,
        trace: TraceLog | None = None,
    ) -> None:
        self._clock = clock
        self._subsystems: list[Subsystem] = list(subsystems)
        self._params: ValveParams = params
        self._calibrator: PreValveCalibrator = calibrator or IdentityCalibrator()
        self.trace: TraceLog = trace if trace is not None else TraceLog()
        self._ctx = _ContainerContext(self, clock)

        self._broadcast_id: int = 0
        self._stage_version: int = 0
        self._evaluating: bool = False
        self._pending: bool = False
        self._wake_handle: CancelHandle | None = None
        self._next_wake_ms: int | None = None
        self._is_idle: bool = False
        self._shadow: dict[str, dict[str, Any]] = {}

        if hasattr(self._clock, "set_task_error_handler"):
            self._clock.set_task_error_handler(self._on_task_error)

        self.trace.record(
            "TRACE_META",
            self._clock.now_ms(),
            {"dynamics_version": DYNAMICS_VERSION},
        )

        for sub in self._subsystems:
            if hasattr(sub, "bind"):
                sub.bind(self._ctx)
            if hasattr(sub, "trace") and getattr(sub, "trace") is None:
                setattr(sub, "trace", self.trace)

    @property
    def ctx(self) -> _ContainerContext:
        return self._ctx

    @property
    def params(self) -> ValveParams:
        return self._params

    @property
    def stage_version(self) -> int:
        return self._stage_version

    @property
    def next_wake_ms(self) -> int | None:
        return self._next_wake_ms

    @property
    def broadcast_count(self) -> int:
        return self._broadcast_id

    @property
    def subsystems(self) -> tuple[Subsystem, ...]:
        return tuple(self._subsystems)

    def _on_task_error(self, exc: BaseException) -> None:
        self.trace.record(
            "SUBSYSTEM_ERROR",
            self._clock.now_ms(),
            {"source": "async_task", "error": f"{type(exc).__name__}: {exc}"},
        )

    def set_params(self, params: ValveParams) -> None:
        self._params = params
        self.trace.record(
            "PARAMS_CHANGED",
            self._clock.now_ms(),
            {
                "u_floor": float(params.u_floor),
                "beta": float(params.beta),
                "theta_max": float(params.theta_max),
                "p_min": float(params.p_min),
            },
        )
        self.request_evaluate()

    def request_evaluate(self) -> None:
        if self._evaluating:
            self._pending = True
            return
        self.evaluate()

    def sample_stage(self) -> tuple[int, tuple[StageItemSnapshot, ...]]:
        """Atomically return (stage_version, on-stage snapshot) without mutating envelopes."""
        now_ms = self._clock.now_ms()
        collected = self._collect(now_ms)
        stage = StageSampler.sample(collected, now_ms, self._params)
        self.trace.record(
            "DIAG_STAGE_SAMPLED",
            now_ms,
            {
                "stage_version": self._stage_version,
                "stage_ids": [item.signal_id for item in stage],
            },
        )
        return self._stage_version, stage

    def _collect(self, now_ms: int) -> list[tuple[str, SignalEnvelope]]:
        collected: list[tuple[str, SignalEnvelope]] = []
        for sub in self._subsystems:
            try:
                envs = sub.observe_envelopes(now_ms)
            except Exception as exc:
                self.trace.record(
                    "SUBSYSTEM_ERROR",
                    now_ms,
                    {"source": sub.name, "phase": "observe", "error": f"{type(exc).__name__}: {exc}"},
                )
                continue
            for env in envs:
                collected.append((sub.name, env))
        return collected

    def _sync_trace(self, collected: list[tuple[str, SignalEnvelope]], now_ms: int) -> None:
        seen: set[str] = set()
        new_sensory: list[SignalEnvelope] = []
        for _, env in collected:
            sid = env.signal_id
            seen.add(sid)
            if sid not in self._shadow and env.kind == SignalKind.SENSORY_ONSET:
                new_sensory.append(env)

        if new_sensory:
            current_stage = StageSampler.sample(collected, now_ms, self._params)
            for env in new_sensory:
                calibrated = self._calibrator.calibrate_onset_urgency(env, current_stage, self._ctx)
                env.u0 = max(0.0, min(1.0, float(calibrated)))

        for _, env in collected:
            sid = env.signal_id
            state = envelope_state_dict(env)
            prev = self._shadow.get(sid)
            if prev is None:
                self._shadow[sid] = state
                self.trace.record("SIGNAL_EMITTED", now_ms, state)
            elif state != prev:
                prev_kappa = prev.get("kappa", 0.0)
                self._shadow[sid] = state
                self.trace.record("ENVELOPE_UPDATED", now_ms, state)
                if prev_kappa > 0.0 and env.kappa <= 0.0:
                    self.trace.record(
                        "KAPPA_CLOSED",
                        now_ms,
                        {
                            "signal_id": sid,
                            "source": env.source,
                            "kind": env.kind.value if hasattr(env.kind, "value") else str(env.kind),
                            "payload": env.payload,
                        },
                    )

        removed_ids = [sid for sid in self._shadow if sid not in seen]
        for sid in removed_ids:
            old = self._shadow.pop(sid)
            self.trace.record(
                "SIGNAL_REMOVED",
                now_ms,
                {"signal_id": sid, "source": old.get("source"), "kind": old.get("kind")},
            )

    def _record_env_update(self, env: SignalEnvelope, now_ms: int) -> None:
        state = envelope_state_dict(env)
        self._shadow[env.signal_id] = state
        self.trace.record("ENVELOPE_UPDATED", now_ms, state)

    def _dissolve_expired_coalitions(
        self,
        collected: list[tuple[str, SignalEnvelope]],
        env_map: dict[str, SignalEnvelope],
        now_ms: int,
    ) -> None:
        """Irreversibly seal companions whose root anchor has faded below p_min (before any re-ignition)."""
        p_min = self._params.p_min
        for _, env in collected:
            if env.anchor_id is None or env.stage_onset_ms is None or env.p0 <= 0.0:
                continue
            root = resolve_root_env(env, env_map)
            if root is not None and raw_presence(root, now_ms) > p_min:
                continue
            orig_anchor = env.anchor_id
            env.p0 = 0.0
            if env.kappa <= 0.0:
                env.u0 = 0.0
                if env.last_fired_ms is None:
                    env.last_fired_ms = now_ms
            self._stage_version += 1
            self.trace.record(
                "COALITION_DISSOLVED",
                now_ms,
                {
                    "stage_version": self._stage_version,
                    "signal_id": env.signal_id,
                    "anchor_id": orig_anchor,
                    "source": env.source,
                    "kind": env.kind.value if hasattr(env.kind, "value") else str(env.kind),
                },
            )
            self._record_env_update(env, now_ms)

    def _settle_pending_companions(
        self,
        collected: list[tuple[str, SignalEnvelope]],
        env_map: dict[str, SignalEnvelope],
        now_ms: int,
    ) -> bool:
        """Settle anchor_id != None and stage_onset_ms is None signals atomically.

        Returns True when any companion was stripped back to a root pulse and needs re-evaluation.
        """
        p_min = self._params.p_min
        u_floor = self._params.u_floor
        needs_reloop = False
        for _, env in collected:
            if env.anchor_id is None or env.stage_onset_ms is not None:
                continue
            root = resolve_root_env(env, env_map)
            # Branch 3a: root is currently on stage -> freeze root anchor and merge silently.
            if root is not None and raw_presence(root, now_ms) > p_min:
                orig_anchor = env.anchor_id
                env.anchor_id = root.signal_id
                env.stage_onset_ms = now_ms
                if env.kappa <= 0.0:
                    env.last_fired_ms = now_ms
                self._stage_version += 1
                self.trace.record(
                    "COALITION_MERGED",
                    now_ms,
                    {
                        "stage_version": self._stage_version,
                        "signal_id": env.signal_id,
                        "anchor_id": orig_anchor,
                        "root_anchor_id": root.signal_id,
                        "source": env.source,
                        "kind": env.kind.value if hasattr(env.kind, "value") else str(env.kind),
                    },
                )
                self._record_env_update(env, now_ms)
                continue

            # Branch 3b: root is still off-stage and alive -> hold pending within tau_u TTL.
            if (
                root is not None
                and root.stage_onset_ms is None
                and vitality(root, now_ms, env_map=env_map, p_min=p_min) > p_min
                and (now_ms - env.onset_ms) <= eff_tau_u(env)
            ):
                continue

            # Branch 3c: root missing, faded, or pending TTL expired.
            if urgency(env, now_ms) > u_floor or kappa_at(env, now_ms) > u_floor:
                # Preserve urgent signals (e.g. long-running action failure/completion) as root pulses.
                env.anchor_id = None
                self._record_env_update(env, now_ms)
                needs_reloop = True
            else:
                env.p0 = 0.0
                env.u0 = 0.0
                env.kappa = 0.0
                env.last_fired_ms = now_ms
                self._record_env_update(env, now_ms)
        return needs_reloop

    def _on_wake(self) -> None:
        self._wake_handle = None
        self._next_wake_ms = None
        self.evaluate()

    def _reschedule(self, collected: list[tuple[str, SignalEnvelope]], now_ms: int) -> None:
        if self._wake_handle is not None:
            self._wake_handle.cancel()
            self._wake_handle = None
            self._next_wake_ms = None

        envs = [env for _, env in collected]
        t_cross = find_next_crossing(envs, now_ms, self._params)
        if t_cross is None:
            if not self._is_idle:
                self._is_idle = True
                self.trace.record("IDLE_SLEEP", now_ms, {"pending_signals": len(envs)})
            return

        self._is_idle = False
        self._next_wake_ms = t_cross
        self._wake_handle = self._clock.schedule_at(t_cross, self._on_wake)

    def evaluate(self) -> None:
        if self._evaluating:
            self._pending = True
            return

        self._evaluating = True
        try:
            collected: list[tuple[str, SignalEnvelope]] = []
            now_ms = self._clock.now_ms()
            iterations = 0
            while True:
                iterations += 1
                if iterations > _MAX_EVAL_ITERATIONS:
                    self.trace.record(
                        "NOTE",
                        now_ms,
                        {"message": f"evaluate iteration guard reached ({_MAX_EVAL_ITERATIONS})"},
                    )
                    break

                self._pending = False
                now_ms = self._clock.now_ms()
                collected = self._collect(now_ms)
                self._sync_trace(collected, now_ms)
                env_map = {env.signal_id: env for _, env in collected}

                # Step 0: Irreversibly dissolve companions whose roots already faded.
                self._dissolve_expired_coalitions(collected, env_map, now_ms)

                # Step 1: Stateless winner-take-all competition valve (coalition pooled roots only).
                decision = CompetitionValve.select(collected, now_ms, self._params)
                promoted_from: str | None = None
                winner: SignalEnvelope | None = None

                # Step 2: Activate winner, discharge, and promote to root if it was anchored.
                if decision.fired and decision.winner_env is not None:
                    winner = decision.winner_env
                    promoted_from = winner.anchor_id
                    winner.stage_onset_ms = now_ms
                    winner.fired_count += 1
                    winner.last_fired_ms = now_ms
                    if winner.anchor_id is not None:
                        winner.anchor_id = None
                    self._stage_version += 1

                # Step 3: Settle pending companions regardless of whether an ignition happened.
                if self._settle_pending_companions(collected, env_map, now_ms):
                    self._pending = True

                if winner is None:
                    if not self._pending:
                        break
                    continue

                # Step 4: Freeze Stage snapshot (including same-ms merged companions), log & fan-out.
                stage = StageSampler.sample(collected, now_ms, self._params)
                focus = next(
                    (item for item in stage if item.signal_id == winner.signal_id),
                    stage[0],
                )
                self._broadcast_id += 1
                packet = BroadcastPacket(
                    broadcast_id=self._broadcast_id,
                    timestamp_ms=now_ms,
                    threshold_theta=decision.threshold_theta,
                    focus=focus,
                    focus_urgency_u=decision.winner_u,
                    stage=stage,
                )

                ign_data: dict[str, Any] = {
                    "broadcast_id": packet.broadcast_id,
                    "stage_version": self._stage_version,
                    "focus_id": focus.signal_id,
                    "focus_source": focus.source,
                    "focus_kind": focus.kind.value if hasattr(focus.kind, "value") else str(focus.kind),
                    "fired_count": int(focus.fired_count),
                    "u": float(decision.winner_u),
                    "theta": float(decision.threshold_theta),
                    "stage_p_sum": float(decision.stage_p_sum),
                    "stage_ids": [item.signal_id for item in stage],
                    "candidates_digest": decision.candidates_digest,
                    "focus_text": str(focus.payload.get("text", "")),
                }
                if promoted_from is not None:
                    ign_data["promoted_from_anchor"] = promoted_from
                self.trace.record("IGNITION_BROADCAST", now_ms, ign_data)
                self._record_env_update(winner, now_ms)

                # Non-blocking fan-out in registration order.
                for sub in self._subsystems:
                    try:
                        if getattr(sub, "is_streaming", False) and hasattr(sub, "on_interrupt_broadcast"):
                            sub.on_interrupt_broadcast(packet, self._ctx)  # type: ignore[attr-defined]
                        else:
                            sub.on_broadcast(packet, self._ctx)
                    except Exception as exc:
                        self.trace.record(
                            "SUBSYSTEM_ERROR",
                            now_ms,
                            {"source": sub.name, "phase": "on_broadcast", "error": f"{type(exc).__name__}: {exc}"},
                        )

            # Final collect/trace sync & reschedule single earliest crossing wake.
            now_ms = self._clock.now_ms()
            collected = self._collect(now_ms)
            self._sync_trace(collected, now_ms)
            self._reschedule(collected, now_ms)
        finally:
            self._evaluating = False
