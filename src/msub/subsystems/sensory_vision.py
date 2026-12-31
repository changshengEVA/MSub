"""Visual sensory subsystem with resting scene buffer, cross-modal resonance, and active foveation.

Strict invariants:
- INV-1: Reacts only to immutable BroadcastPacket; stores raw images & vectors in PerceptRegistry.
- INV-2: Uses ctx.now_ms() only (no naked wall-clock reads).
- INV-4: Static unchanged background sits off-stage inside VisualSceneBuffer (zero Theta inflation)
  and surfaces into Stage upon cross-modal broadcast resonance or physical change-edge onset.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
import inspect
import re
from typing import Any

from msub.contracts.clock import RuntimeContext
from msub.contracts.media import DEFAULT_PERCEPT_REGISTRY, PerceptRegistry, cosine_similarity
from msub.contracts.signals import BroadcastPacket, SignalEnvelope, SignalKind
from msub.core.dynamics import P_MIN, presence
from msub.subsystems.base import BaseSubsystem

_VISUAL_ANCHOR_TEXT = "查看屏幕或监视器画面、摄像头视野、眼前桌面与现实环境、图像颜色文字与人物物品"
_COORD_PAIR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*[,，\s]\s*(-?\d+(?:\.\d+)?)")

FoveateHandler = Callable[[float, float, dict[str, Any]], Awaitable[None] | None]


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _parse_gaze_arg(raw: str, fallback: tuple[float, float] = (0.5, 0.5)) -> tuple[float, float]:
    s = str(raw or "").strip().lower()
    if not s:
        return fallback
    if s in ("center", "centre", "middle", "中央", "中间"):
        return (0.5, 0.5)
    m = _COORD_PAIR_RE.search(s)
    if not m:
        return fallback
    try:
        x = float(m.group(1))
        y = float(m.group(2))
    except ValueError:
        return fallback
    # If caller gave percentage like 85, 18 normalize to 0..1 gracefully.
    if x > 1.0 or y > 1.0:
        if x <= 100.0 and y <= 100.0:
            x /= 100.0
            y /= 100.0
    return (_clamp01(x), _clamp01(y))


def _cell_box_norm(col: int, row: int, cols: int, rows: int) -> tuple[float, float, float, float]:
    cw = 1.0 / max(1, cols)
    ch = 1.0 / max(1, rows)
    return (col * cw, row * ch, (col + 1) * cw, (row + 1) * ch)


@dataclass
class VisualSceneBuffer:
    """Off-stage persistent visual resting scene (zero P/Theta load while static)."""

    scene_id: str
    description: str
    overview_media_ref: str | None
    fovea_media_ref: str | None
    gaze_xy: tuple[float, float]
    global_vec: tuple[float, ...]
    grid_vecs: dict[tuple[int, int], tuple[float, ...]]
    grid_shape: tuple[int, int]
    updated_ms: int
    origin: str = "vision_desktop"


@dataclass(frozen=True)
class CognitiveGapRegion:
    """Normalized screen region highlighted in amber as a perceptual/cognitive gap."""

    cell: tuple[int, int] | None
    center_xy: tuple[float, float]
    box_norm: tuple[float, float, float, float]
    reason: str
    score: float
    created_ms: int
    source_signal_id: str = ""


class VisualSensorySubsystem(BaseSubsystem):
    """Peer visual cortex subsystem (resting scene buffer + attention bias + active foveation)."""

    modality: str = "vision"

    def __init__(
        self,
        name: str = "sensory_vision",
        *,
        embedder: Any | None = None,
        foveate_fn: FoveateHandler | None = None,
        percept_registry: PerceptRegistry = DEFAULT_PERCEPT_REGISTRY,
        attend_threshold: float = 0.28,
        attention_gain_alpha: float = 0.85,
    ) -> None:
        super().__init__(name)
        self._embedder = embedder
        self._foveate_fn: FoveateHandler | None = foveate_fn
        self._percept_registry = percept_registry
        self._attend_threshold = float(attend_threshold)
        self._alpha = float(attention_gain_alpha)
        self._scene_seq: int = 0
        self._scene_buffer: VisualSceneBuffer | None = None
        self._gaze_xy: tuple[float, float] = (0.5, 0.5)
        self._attention_weights: dict[tuple[int, int], float] = {}
        self._cognitive_gaps: list[CognitiveGapRegion] = []
        self._anchor_vec: tuple[float, ...] | None = None
        self._anchor_loading: bool = False
        self._last_echo_ms: int = -10_000_000
        self._last_echo_scene_id: str = ""
        self._query_vec_cache: dict[str, tuple[float, ...]] = {}

    @property
    def gaze_xy(self) -> tuple[float, float]:
        return self._gaze_xy

    @property
    def scene_buffer(self) -> VisualSceneBuffer | None:
        return self._scene_buffer

    def set_embedder(self, embedder: Any | None) -> None:
        self._embedder = embedder
        self._anchor_vec = None

    def set_foveate_handler(self, fn: FoveateHandler | None) -> None:
        self._foveate_fn = fn

    def set_gaze_xy(self, gx: float, gy: float) -> None:
        self._gaze_xy = (_clamp01(gx), _clamp01(gy))

    def attention_weights(self, now_ms: int | None = None) -> dict[tuple[int, int], float]:
        del now_ms
        return dict(self._attention_weights)

    def active_gaps(self) -> tuple[CognitiveGapRegion, ...]:
        return tuple(self._cognitive_gaps)

    def set_peripheral_gaps(self, gaps: list[CognitiveGapRegion]) -> None:
        kept = [g for g in self._cognitive_gaps if g.reason != "peripheral_suppressed"]
        kept.extend(gaps)
        self._cognitive_gaps = kept[-8:]

    def clear_gaps_near(self, gx: float, gy: float, *, radius: float = 0.20) -> None:
        kept: list[CognitiveGapRegion] = []
        for g in self._cognitive_gaps:
            dx = g.center_xy[0] - gx
            dy = g.center_xy[1] - gy
            if (dx * dx + dy * dy) ** 0.5 > radius:
                kept.append(g)
        self._cognitive_gaps = kept

    def _register_media_opt(
        self,
        data_uri: str | None,
        *,
        role: str,
        label: str,
        width: int = 0,
        height: int = 0,
    ) -> str | None:
        if not data_uri:
            return None
        return self._percept_registry.register_media(
            data_uri,
            role=role,
            label=label,
            width=width,
            height=height,
        )

    def _register_vec_opt(self, vec: tuple[float, ...] | list[float] | None, *, label: str) -> str | None:
        if not vec:
            return None
        return self._percept_registry.register_vector(vec, label=label)

    def update_resting_scene(
        self,
        description: str,
        *,
        overview_data_uri: str | None = None,
        fovea_data_uri: str | None = None,
        overview_media_ref: str | None = None,
        fovea_media_ref: str | None = None,
        overview_size: tuple[int, int] = (640, 360),
        fovea_size: tuple[int, int] = (420, 420),
        gaze_xy: tuple[float, float] | None = None,
        global_vec: list[float] | tuple[float, ...] | None = None,
        grid_vecs: Mapping[tuple[int, int], list[float] | tuple[float, ...]] | None = None,
        grid_shape: tuple[int, int] = (4, 3),
        origin: str = "vision_desktop",
        now_ms: int | None = None,
    ) -> VisualSceneBuffer:
        """Update the off-stage resting scene buffer WITHOUT emitting a Stage envelope."""
        self._scene_seq += 1
        gx, gy = self._gaze_xy if gaze_xy is None else (_clamp01(gaze_xy[0]), _clamp01(gaze_xy[1]))
        self._gaze_xy = (gx, gy)

        ov_ref = overview_media_ref or self._register_media_opt(
            overview_data_uri,
            role="overview",
            label="全局低清余光概览(640x360，小字可能模糊)",
            width=overview_size[0],
            height=overview_size[1],
        )
        fv_ref = fovea_media_ref or self._register_media_opt(
            fovea_data_uri,
            role="fovea",
            label=f"1:1高清中央凹切片(视线中心 gaze=({gx:.2f}, {gy:.2f}))",
            width=fovea_size[0],
            height=fovea_size[1],
        )
        t_now = (
            int(now_ms)
            if now_ms is not None
            else (self._ctx.now_ms() if self._ctx is not None else 0)
        )
        buf = VisualSceneBuffer(
            scene_id=f"scene:{self._scene_seq}",
            description=str(description or "").strip(),
            overview_media_ref=ov_ref,
            fovea_media_ref=fv_ref,
            gaze_xy=(gx, gy),
            global_vec=tuple(float(v) for v in global_vec) if global_vec else (),
            grid_vecs={
                (int(c), int(r)): tuple(float(v) for v in vec)
                for (c, r), vec in (grid_vecs or {}).items()
                if vec
            },
            grid_shape=(max(1, int(grid_shape[0])), max(1, int(grid_shape[1]))),
            updated_ms=t_now,
            origin=str(origin or "vision_desktop").strip().lower(),
        )
        self._scene_buffer = buf
        return buf

    def ingest(
        self,
        description: str,
        *,
        stimulus_kind: str = "env",
        origin: str | None = None,
        u0: float = 0.72,
        p0: float = 0.88,
        tau_p_ms: float = 6000.0,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> SignalEnvelope:
        payload: dict[str, Any] = dict(extra_payload) if extra_payload else {}
        payload["text"] = str(description)
        payload["stimulus_kind"] = str(stimulus_kind)
        payload["modality"] = self.modality

        clean_origin = str(origin).strip().lower() if origin is not None else ""
        if clean_origin:
            payload["origin"] = clean_origin

        return self.emit(
            SignalKind.SENSORY_ONSET,
            payload,
            p0=p0,
            u0=u0,
            tau_p_ms=tau_p_ms,
            tau_r_ms=1000.0,
            kappa=0.0,
        )

    def ingest_visual_event(
        self,
        description: str,
        *,
        overview_data_uri: str | None = None,
        fovea_data_uri: str | None = None,
        overview_media_ref: str | None = None,
        fovea_media_ref: str | None = None,
        overview_size: tuple[int, int] = (640, 360),
        fovea_size: tuple[int, int] = (420, 420),
        embedding_vec: list[float] | tuple[float, ...] | None = None,
        gaze_xy: tuple[float, float] | None = None,
        cell: tuple[int, int] | None = None,
        percept_key: str | None = None,
        foveated: bool = False,
        stimulus_kind: str = "env",
        origin: str = "vision_desktop",
        u0: float = 0.72,
        p0: float = 0.88,
        tau_p_ms: float = 8000.0,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> SignalEnvelope:
        """Emit a visual SENSORY_ONSET carrying out-of-band media/vector refs and attention gain."""
        gx, gy = self._gaze_xy if gaze_xy is None else (_clamp01(gaze_xy[0]), _clamp01(gaze_xy[1]))
        self._gaze_xy = (gx, gy)

        ov_ref = overview_media_ref or self._register_media_opt(
            overview_data_uri,
            role="overview",
            label="全局低清余光概览(640x360，小字可能模糊)",
            width=overview_size[0],
            height=overview_size[1],
        )
        fv_ref = fovea_media_ref or self._register_media_opt(
            fovea_data_uri,
            role="fovea",
            label=f"1:1高清中央凹切片(视线中心 gaze=({gx:.2f}, {gy:.2f}))",
            width=fovea_size[0],
            height=fovea_size[1],
        )
        emb_ref = self._register_vec_opt(embedding_vec, label=description[:48])

        eff_u0 = _clamp01(u0)
        if cell is not None:
            gain = self._attention_weights.get((int(cell[0]), int(cell[1])), 1.0)
            eff_u0 = _clamp01(eff_u0 * gain)

        if foveated:
            self.clear_gaps_near(gx, gy)
            if self._ctx is not None:
                now_ms = self._ctx.now_ms()
                for prev in self._store.all():
                    if (
                        prev.stage_onset_ms is not None
                        and isinstance(prev.payload, Mapping)
                        and bool(prev.payload.get("foveated"))
                    ):
                        cur_p = presence(prev, now_ms)
                        if cur_p > P_MIN:
                            prev.p0 = min(cur_p, 0.25)
                            prev.stage_onset_ms = now_ms
                            prev.tau_p_ms = min(prev.tau_p_ms, 1_800.0)

        payload: dict[str, Any] = dict(extra_payload) if extra_payload else {}
        payload["gaze_xy"] = [round(gx, 4), round(gy, 4)]
        payload["foveated"] = bool(foveated)
        if ov_ref:
            payload["media_ref"] = ov_ref
        if fv_ref:
            payload["fovea_ref"] = fv_ref
        if emb_ref:
            payload["embedding_ref"] = emb_ref
        if percept_key:
            payload["percept_key"] = str(percept_key)
        elif cell is not None:
            payload["percept_key"] = f"grid:{cell[0]},{cell[1]}"
        if cell is not None:
            payload["grid_cell"] = [int(cell[0]), int(cell[1])]

        return self.ingest(
            description,
            stimulus_kind=stimulus_kind,
            origin=origin,
            u0=eff_u0,
            p0=p0,
            tau_p_ms=tau_p_ms,
            extra_payload=payload,
        )

    def _emit_scene_echo(self, scene: VisualSceneBuffer, now_ms: int, reason_sim: float) -> SignalEnvelope:
        self._last_echo_ms = int(now_ms)
        self._last_echo_scene_id = scene.scene_id
        gx, gy = scene.gaze_xy
        payload: dict[str, Any] = {
            "gaze_xy": [round(gx, 4), round(gy, 4)],
            "foveated": False,
            "scene_echo": True,
            "scene_id": scene.scene_id,
            "resonance_score": round(float(reason_sim), 4),
        }
        if scene.overview_media_ref:
            payload["media_ref"] = scene.overview_media_ref
        if scene.fovea_media_ref:
            payload["fovea_ref"] = scene.fovea_media_ref
        if scene.global_vec:
            payload["embedding_ref"] = self._percept_registry.register_vector(
                scene.global_vec,
                label=f"{scene.scene_id}:global",
            )
        text = scene.description or f"当前视野概览（视线中心 ({gx:.2f}, {gy:.2f})）"
        return self.ingest(
            text,
            stimulus_kind="env",
            origin=scene.origin,
            u0=0.55,
            p0=0.88,
            tau_p_ms=12_000.0,
            extra_payload=payload,
        )

    def _apply_resonance(
        self,
        focus_vec: tuple[float, ...],
        packet: BroadcastPacket,
        now_ms: int,
        *,
        anchor_vec: tuple[float, ...] | None = None,
    ) -> None:
        scene = self._scene_buffer
        if scene is None:
            return

        cols, rows = scene.grid_shape
        has_unclosed = bool(packet.focus.is_unclosed or any(it.is_unclosed for it in packet.stage))

        best_patch_sim = 0.0
        best_cell: tuple[int, int] | None = None
        new_weights: dict[tuple[int, int], float] = {}
        for cell, p_vec in scene.grid_vecs.items():
            sim = cosine_similarity(focus_vec, p_vec)
            if sim > best_patch_sim:
                best_patch_sim = sim
                best_cell = cell
            if has_unclosed:
                new_weights[cell] = 1.0 + self._alpha * max(0.0, sim)

        if has_unclosed and new_weights:
            self._attention_weights = new_weights
            if best_cell is not None and best_patch_sim >= self._attend_threshold:
                box = _cell_box_norm(best_cell[0], best_cell[1], cols, rows)
                cx = 0.5 * (box[0] + box[2])
                cy = 0.5 * (box[1] + box[3])
                gap = CognitiveGapRegion(
                    cell=best_cell,
                    center_xy=(cx, cy),
                    box_norm=box,
                    reason="attention_bias",
                    score=best_patch_sim,
                    created_ms=now_ms,
                    source_signal_id=packet.focus.signal_id,
                )
                self._cognitive_gaps = [
                    g for g in self._cognitive_gaps if g.reason != "attention_bias"
                ]
                self._cognitive_gaps.append(gap)

        global_sim = cosine_similarity(focus_vec, scene.global_vec) if scene.global_vec else 0.0
        anchor_sim = cosine_similarity(focus_vec, anchor_vec) if anchor_vec else 0.0
        peak_sim = max(best_patch_sim, global_sim, anchor_sim)

        vision_on_stage = any(item.source == self._name for item in packet.stage)
        cooled_down = (
            (now_ms - self._last_echo_ms >= 1500)
            or (self._last_echo_scene_id != scene.scene_id)
        )
        if (not vision_on_stage) and cooled_down and peak_sim >= self._attend_threshold:
            self._emit_scene_echo(scene, now_ms, peak_sim)

    async def _embed_text_cached(self, text: str) -> tuple[float, ...] | None:
        clean = str(text or "").strip()
        if not clean or self._embedder is None:
            return None
        cached = self._query_vec_cache.get(clean)
        if cached is not None:
            return cached
        vecs = await self._embedder.embed([clean])
        if not vecs or not vecs[0]:
            return None
        tup = tuple(float(v) for v in vecs[0])
        if len(self._query_vec_cache) > 128:
            self._query_vec_cache.pop(next(iter(self._query_vec_cache)))
        self._query_vec_cache[clean] = tup
        return tup

    def on_broadcast(self, packet: BroadcastPacket, ctx: RuntimeContext) -> None:
        focus = packet.focus
        now = ctx.now_ms()
        payload = focus.payload if isinstance(focus.payload, Mapping) else {}
        tool_name = str(payload.get("tool") or "").strip().lower()

        # 1. Track top-down gaze volition as an amber cognitive-gap target awaiting foveation.
        if focus.kind == SignalKind.VOLITION and tool_name == "gaze":
            gx, gy = _parse_gaze_arg(str(payload.get("text") or ""), self._gaze_xy)
            half = 0.08
            gap = CognitiveGapRegion(
                cell=None,
                center_xy=(gx, gy),
                box_norm=(
                    _clamp01(gx - half),
                    _clamp01(gy - half),
                    _clamp01(gx + half),
                    _clamp01(gy + half),
                ),
                reason="top_down_gaze",
                score=1.0,
                created_ms=now,
                source_signal_id=focus.signal_id,
            )
            self._cognitive_gaps = [g for g in self._cognitive_gaps if g.reason != "top_down_gaze"]
            self._cognitive_gaps.append(gap)
            return

        # 2. Clear resolved top-down / attention gap hints when no unclosed tension remains.
        has_unclosed = bool(focus.is_unclosed or any(it.is_unclosed for it in packet.stage))
        if not has_unclosed:
            self._cognitive_gaps = [
                g for g in self._cognitive_gaps if g.reason == "peripheral_suppressed"
            ]

        if focus.source == self._name:
            return
        if self._scene_buffer is None:
            return
        if tool_name:
            return

        # 3. Synchronous resonance when broadcast already carries a shared-space embedding_ref.
        emb_ref = str(payload.get("embedding_ref") or "").strip()
        focus_vec = self._percept_registry.get_vector(emb_ref) if emb_ref else None
        if focus_vec is not None:
            self._apply_resonance(focus_vec, packet, now, anchor_vec=self._anchor_vec)
            return

        # 4. Async embedding lookup against scene buffer & visual modality anchor.
        focus_text = str(payload.get("text") or "").strip()
        if not focus_text or self._embedder is None:
            return

        async def _resonate() -> None:
            try:
                if self._anchor_vec is None and not self._anchor_loading:
                    self._anchor_loading = True
                    try:
                        self._anchor_vec = await self._embed_text_cached(_VISUAL_ANCHOR_TEXT)
                    finally:
                        self._anchor_loading = False
                vec = await self._embed_text_cached(focus_text)
                if vec is not None:
                    self._apply_resonance(vec, packet, ctx.now_ms(), anchor_vec=self._anchor_vec)
            except Exception:
                return

        ctx.spawn(_resonate())

    async def handle_gaze_tool(self, arg: str, meta: dict[str, Any]) -> str | None:
        """Action tool handler for <volition tool=\"gaze\">x, y</volition>."""
        if self._foveate_fn is None:
            return "当前未连接视觉采集源，无法执行视线移动。"
        gx, gy = _parse_gaze_arg(arg, self._gaze_xy)
        res = self._foveate_fn(gx, gy, dict(meta))
        if inspect.isawaitable(res):
            await res
        return None
