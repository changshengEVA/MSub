"""DesktopVisionController bridging screen or camera monitor capturer, oculomotor plant, HUD, and MSub."""
from __future__ import annotations

import asyncio
import time
from typing import Any

from msub.core.dynamics import theta
from msub.subsystems.sensory_vision import CognitiveGapRegion, VisualSensorySubsystem
from msub.vision.camera import Win32CameraCapturer
from msub.vision.capture import DualResFrame, Win32ScreenCapturer
from msub.vision.hud_win32 import CameraMonitorHUD, DesktopVisionHUD
from msub.vision.oculomotor import GridSaliencyDetector, OculomotorPlant


def _cell_center_and_box(col: int, row: int, cols: int, rows: int) -> tuple[tuple[float, float], tuple[float, float, float, float]]:
    cw = 1.0 / max(1, cols)
    ch = 1.0 / max(1, rows)
    box = (col * cw, row * ch, (col + 1) * cw, (row + 1) * ch)
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])), box


def normalize_vision_source(raw: str | None, default: str = "screen") -> str:
    """Normalize vision screen source alias into canonical 'screen' or 'camera'."""
    val = str(raw or "").strip().lower()
    if not val:
        return default
    if val in ("screen", "desktop"):
        return "screen"
    if val in ("camera", "monitor", "webcam"):
        return "camera"
    raise ValueError(f"不支持的视觉源 '{raw}'，请使用 screen 或 camera。")


class DesktopVisionController:
    """Connects physical capture (screen or camera monitor) + closed-form oculomotor plant + dual-color HUD to MSub."""

    def __init__(
        self,
        session: Any,
        capturer: Any,
        *,
        embedder: Any | None = None,
        hud: DesktopVisionHUD | CameraMonitorHUD | None = None,
        enable_hud: bool = False,
        grid_shape: tuple[int, int] = (4, 3),
        tau_gaze_ms: float = 45.0,
        origin: str | None = None,
        scene_label: str | None = None,
        sensor_description: str | None = None,
        sample_interval_ms: int = 350,
        warmup_delay_s: float | None = None,
    ) -> None:
        self.session = session
        self.capturer = capturer
        self.embedder = embedder
        self.is_camera_monitor = bool(getattr(capturer, "is_camera_monitor", False))
        default_origin = "vision_camera" if self.is_camera_monitor else "vision_desktop"
        default_label = "监视器屏幕" if self.is_camera_monitor else "屏幕"
        default_desc = (
            "摄像头实时画面监视器屏幕（双分辨率余光+1:1中央凹眼动注视）"
            if self.is_camera_monitor
            else "双分辨率桌面视觉与双色眼动监视器"
        )
        default_warmup = 0.0 if self.is_camera_monitor else 1.2

        self.origin = str(origin or default_origin)
        self.scene_label = str(scene_label or default_label)
        self.sensor_description = str(sensor_description or default_desc)
        self.grid_shape = (max(1, int(grid_shape[0])), max(1, int(grid_shape[1])))
        self.sample_interval_ms = max(50, int(sample_interval_ms))
        self.warmup_delay_s = max(0.0, float(default_warmup if warmup_delay_s is None else warmup_delay_s))
        self.plant = OculomotorPlant(initial_xy=(0.5, 0.5), tau_ms=tau_gaze_ms)
        self.saliency = GridSaliencyDetector(cols=self.grid_shape[0], rows=self.grid_shape[1])
        fovea_sz = getattr(capturer, "fovea_size", 420)
        if hud is not None:
            self.hud: DesktopVisionHUD | CameraMonitorHUD | None = hud
        elif enable_hud:
            self.hud = (
                CameraMonitorHUD(self.plant, capturer, fovea_size_px=fovea_sz)
                if self.is_camera_monitor
                else DesktopVisionHUD(self.plant, fovea_size_px=fovea_sz)
            )
        else:
            self.hud = None
        self._stop_event = asyncio.Event()
        self._last_grid_embed_s: float = 0.0
        self._reset_task: asyncio.Task[None] | None = None
        self._stopped: bool = False
        self.visual: VisualSensorySubsystem = session.visual_sensory
        self._bind_visual()
        if hasattr(self.session, "register_local_sensor"):
            self.session.register_local_sensor(
                self.origin, self.sensor_description, modality="vision"
            )
        self._unsub_reset = (
            self.session.subscribe_reset(self._on_session_reset)
            if hasattr(self.session, "subscribe_reset")
            else None
        )

    def _bind_visual(self) -> None:
        self.visual = self.session.visual_sensory
        self.visual.set_foveate_handler(self.foveate)
        if self.embedder is not None:
            self.visual.set_embedder(self.embedder)

    def _on_session_reset(self) -> None:
        if self._stopped:
            return
        self._bind_visual()
        self.saliency.reset()
        try:
            loop = asyncio.get_running_loop()
            self._reset_task = loop.create_task(
                self.prime_resting_scene(include_grid_patches=True)
            )
        except RuntimeError:
            pass

    def _current_theta(self) -> float:
        now = self.session.clock.now_ms()
        live_envs = []
        for sub in self.session.container.subsystems:
            live_envs.extend(sub.observe_envelopes(now))
        th, _ = theta(live_envs, now, self.session.container.params)
        return float(th)

    async def _embed_frame(self, frame: DualResFrame) -> tuple[list[float] | None, dict[tuple[int, int], list[float]]]:
        if self.embedder is None or not getattr(self.embedder, "supports_images", False):
            return None, {}
        items: list[dict[str, str]] = [{"image": frame.overview_data_uri}]
        keys: list[tuple[int, int]] = []
        for cell, uri in sorted(frame.grid_patch_uris.items()):
            items.append({"image": uri})
            keys.append(cell)
        try:
            vecs = await self.embedder.embed_multimodal(items)
        except Exception:
            return None, {}
        global_vec = vecs[0] if vecs else None
        grid_vecs = {keys[i]: vecs[i + 1] for i in range(len(keys)) if i + 1 < len(vecs)}
        return global_vec, grid_vecs

    async def prime_resting_scene(
        self,
        description: str | None = None,
        *,
        gaze_xy: tuple[float, float] = (0.5, 0.5),
        include_grid_patches: bool = True,
    ) -> DualResFrame:
        """Capture and store the initial off-stage resting scene WITHOUT emitting a Stage pulse."""
        desc = description if description is not None else f"当前{self.scene_label}概览画面"
        self.plant.set_target(gaze_xy[0], gaze_xy[1], time.perf_counter() * 1000.0)
        frame = await asyncio.to_thread(
            self.capturer.capture, gaze_xy, include_grid_patches=include_grid_patches
        )
        self.saliency.update(frame.grid_luma, theta_now=self._current_theta())
        global_vec, grid_vecs = await self._embed_frame(frame)
        if include_grid_patches and grid_vecs:
            self._last_grid_embed_s = time.perf_counter()
        self.visual.update_resting_scene(
            desc,
            overview_data_uri=frame.overview_data_uri,
            fovea_data_uri=frame.fovea_data_uri,
            overview_size=frame.overview_size,
            fovea_size=(
                frame.fovea_box_px[2] - frame.fovea_box_px[0],
                frame.fovea_box_px[3] - frame.fovea_box_px[1],
            ),
            gaze_xy=gaze_xy,
            global_vec=global_vec,
            grid_vecs=grid_vecs,
            grid_shape=self.grid_shape,
            origin=self.origin,
            now_ms=self.session.clock.now_ms(),
        )
        if self.hud is not None:
            self.hud.update(self.visual.active_gaps())
        return frame

    async def foveate(self, gx: float, gy: float, meta: dict[str, Any] | None = None) -> None:
        """Smoothly glide gaze to (gx, gy), capture 1:1 foveal frame, and emit onto Stage."""
        del meta
        t0 = time.perf_counter() * 1000.0
        self.plant.set_target(gx, gy, t0)
        settle_ms = min(500.0, self.plant.settle_time_ms())
        if settle_ms > 0.0:
            await asyncio.sleep(settle_ms / 1000.0)
        settled_xy = self.plant.advance_to(time.perf_counter() * 1000.0)
        frame = await asyncio.to_thread(
            self.capturer.capture, settled_xy, include_grid_patches=False
        )
        global_vec, _ = await self._embed_frame(frame)
        # Update resting scene buffer silently first with fresh fovea crop.
        self.visual.update_resting_scene(
            f"当前{self.scene_label}概览（视线已注视 ({settled_xy[0]:.2f}, {settled_xy[1]:.2f})）",
            overview_data_uri=frame.overview_data_uri,
            fovea_data_uri=frame.fovea_data_uri,
            overview_size=frame.overview_size,
            fovea_size=(
                frame.fovea_box_px[2] - frame.fovea_box_px[0],
                frame.fovea_box_px[3] - frame.fovea_box_px[1],
            ),
            gaze_xy=settled_xy,
            global_vec=global_vec,
            grid_vecs=self.visual.scene_buffer.grid_vecs if self.visual.scene_buffer else None,
            grid_shape=self.grid_shape,
            origin=self.origin,
            now_ms=self.session.clock.now_ms(),
        )
        self.visual.ingest_visual_event(
            f"已将视线移至 ({settled_xy[0]:.2f}, {settled_xy[1]:.2f}) 并获取 1:1 高清中央凹画面",
            overview_media_ref=self.visual.scene_buffer.overview_media_ref if self.visual.scene_buffer else None,
            fovea_media_ref=self.visual.scene_buffer.fovea_media_ref if self.visual.scene_buffer else None,
            embedding_vec=global_vec,
            gaze_xy=settled_xy,
            foveated=True,
            origin=self.origin,
            u0=0.84,
            p0=0.72,
            tau_p_ms=6_000.0,
        )
        if self.hud is not None:
            self.hud.update(self.visual.active_gaps())

    async def step_once(self) -> None:
        """One peripheral sample tick: reflex saccade if u_k > Theta(t), else amber gap overlay."""
        t_wall = time.perf_counter() * 1000.0
        pos, _, is_saccading = self.plant.state_at(t_wall)
        if is_saccading:
            if self.hud is not None:
                self.hud.update(self.visual.active_gaps())
            return

        if hasattr(self.capturer, "sample_grid_luma"):
            grid_luma = await asyncio.to_thread(self.capturer.sample_grid_luma)
        else:
            frame = await asyncio.to_thread(self.capturer.capture, pos, include_grid_patches=False)
            grid_luma = frame.grid_luma
        th = self._current_theta()
        u_floor = float(self.session.container.params.u_floor)
        best_cell, best_u, suppressed = self.saliency.update(
            grid_luma,
            theta_now=th,
            u_floor=u_floor,
            attention_weights=self.visual.attention_weights(self.session.clock.now_ms()),
        )

        cols, rows = self.grid_shape
        now_sim = self.session.clock.now_ms()
        gap_regions: list[CognitiveGapRegion] = []
        for (c, r), u_val in suppressed:
            center, box = _cell_center_and_box(c, r, cols, rows)
            gap_regions.append(
                CognitiveGapRegion(
                    cell=(c, r),
                    center_xy=center,
                    box_norm=box,
                    reason="peripheral_suppressed",
                    score=u_val,
                    created_ms=now_sim,
                )
            )
        self.visual.set_peripheral_gaps(gap_regions)

        if best_cell is not None and best_u > th:
            center, _ = _cell_center_and_box(best_cell[0], best_cell[1], cols, rows)
            # Zero-VLM reflex saccade toward salient change patch.
            self.plant.set_target(center[0], center[1], time.perf_counter() * 1000.0)
            settle_ms = min(350.0, self.plant.settle_time_ms())
            if settle_ms > 0.0:
                await asyncio.sleep(settle_ms / 1000.0)
            settled_xy = self.plant.advance_to(time.perf_counter() * 1000.0)
            need_grid = (time.perf_counter() - self._last_grid_embed_s) >= 5.0
            settled_frame = await asyncio.to_thread(
                self.capturer.capture, settled_xy, include_grid_patches=need_grid
            )
            global_vec, new_grid_vecs = await self._embed_frame(settled_frame)
            if need_grid and new_grid_vecs:
                self._last_grid_embed_s = time.perf_counter()
            merged_grid_vecs = (
                new_grid_vecs
                if (need_grid and new_grid_vecs)
                else (self.visual.scene_buffer.grid_vecs if self.visual.scene_buffer else None)
            )
            self.visual.update_resting_scene(
                f"{self.scene_label}区域({best_cell[0]},{best_cell[1]})出现变化（视线 ({settled_xy[0]:.2f}, {settled_xy[1]:.2f})）",
                overview_data_uri=settled_frame.overview_data_uri,
                fovea_data_uri=settled_frame.fovea_data_uri,
                overview_size=settled_frame.overview_size,
                fovea_size=(
                    settled_frame.fovea_box_px[2] - settled_frame.fovea_box_px[0],
                    settled_frame.fovea_box_px[3] - settled_frame.fovea_box_px[1],
                ),
                gaze_xy=settled_xy,
                global_vec=global_vec,
                grid_vecs=merged_grid_vecs,
                grid_shape=self.grid_shape,
                origin=self.origin,
                now_ms=self.session.clock.now_ms(),
            )
            self.visual.ingest_visual_event(
                f"{self.scene_label}区域({best_cell[0]},{best_cell[1]})发生画面变化",
                overview_media_ref=self.visual.scene_buffer.overview_media_ref if self.visual.scene_buffer else None,
                fovea_media_ref=self.visual.scene_buffer.fovea_media_ref if self.visual.scene_buffer else None,
                embedding_vec=global_vec,
                gaze_xy=settled_xy,
                cell=best_cell,
                percept_key=f"grid:{best_cell[0]},{best_cell[1]}",
                foveated=False,
                origin=self.origin,
                u0=best_u,
                p0=0.85,
                tau_p_ms=8000.0,
            )

        if self.hud is not None:
            self.hud.update(self.visual.active_gaps())

    async def run(self, *, duration_s: float | None = None) -> None:
        self._stopped = False
        self._stop_event.clear()
        try:
            if hasattr(self.capturer, "start"):
                await asyncio.to_thread(self.capturer.start)
            if self.hud is not None:
                self.hud.start()
                if self.warmup_delay_s > 0.0:
                    await asyncio.sleep(self.warmup_delay_s)
            await self.prime_resting_scene(include_grid_patches=False)
            # Populate spatial grid vectors asynchronously without delaying the main loop.
            self._reset_task = asyncio.create_task(
                self.prime_resting_scene(include_grid_patches=True)
            )
            deadline = None if duration_s is None else (time.perf_counter() + max(0.1, float(duration_s)))
            while not self._stop_event.is_set():
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                await self.step_once()
                await asyncio.sleep(self.sample_interval_ms / 1000.0)
        finally:
            self.stop()

    def stop(self) -> None:
        self._stopped = True
        self._stop_event.set()
        if self._reset_task is not None and not self._reset_task.done():
            self._reset_task.cancel()
        self._reset_task = None
        if self._unsub_reset is not None:
            try:
                self._unsub_reset()
            except Exception:
                pass
            self._unsub_reset = None
        if hasattr(self.session, "unregister_local_sensor"):
            self.session.unregister_local_sensor(self.origin, modality="vision")
        if self.hud is not None:
            self.hud.close()
        if hasattr(self.capturer, "close"):
            try:
                self.capturer.close()
            except Exception:
                pass


def build_vision_controller(
    session: Any,
    config: Any | None = None,
    *,
    source: str | None = None,
    camera_device: str | int | None = None,
    enable_hud: bool = True,
    sample_interval_ms: int = 250,
    embedder: Any | None = None,
) -> DesktopVisionController:
    """Create a single-screen DesktopVisionController for either 'screen' or 'camera' monitor."""
    cfg_vision = getattr(config, "vision", None) if config is not None else None
    raw_src = source if source is not None else (getattr(cfg_vision, "source", "screen") if cfg_vision else "screen")
    norm_src = normalize_vision_source(raw_src)

    vis_emb = embedder
    if vis_emb is None and config is not None and getattr(config, "embedding", None) is not None:
        from msub.adapters import EmbeddingClient

        vis_emb = EmbeddingClient(config.embedding, dimensions=config.embedding_dimensions)

    if norm_src == "camera":
        raw_dev = camera_device if camera_device is not None else (
            getattr(cfg_vision, "camera_device", "") if cfg_vision else ""
        )
        dev_spec: str | int | None = raw_dev if (isinstance(raw_dev, int) or str(raw_dev or "").strip()) else None
        capturer: Any = Win32CameraCapturer(device=dev_spec)
    else:
        capturer = Win32ScreenCapturer()

    return DesktopVisionController(
        session,
        capturer,
        embedder=vis_emb,
        enable_hud=enable_hud,
        sample_interval_ms=sample_interval_ms,
    )
