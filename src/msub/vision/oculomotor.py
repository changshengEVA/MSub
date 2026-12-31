"""Closed-form critically damped oculomotor plant and divisive-normalized grid saliency."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import re

_PAIR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*[,，\s]\s*(-?\d+(?:\.\d+)?)")


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def parse_gaze_coords(text: str, fallback: tuple[float, float] = (0.5, 0.5)) -> tuple[float, float]:
    """Parse normalized (x, y) coordinates from gaze tool text."""
    s = str(text or "").strip().lower()
    if not s:
        return fallback
    if s in ("center", "centre", "middle", "中央", "中间"):
        return (0.5, 0.5)
    m = _PAIR_RE.search(s)
    if not m:
        return fallback
    try:
        x = float(m.group(1))
        y = float(m.group(2))
    except ValueError:
        return fallback
    if x > 1.0 or y > 1.0:
        if x <= 100.0 and y <= 100.0:
            x /= 100.0
            y /= 100.0
    return (_clamp01(x), _clamp01(y))


class OculomotorPlant:
    """Exact closed-form 2nd-order critically damped gaze plant (C1 continuous, zero overshoot).

    ODE per axis: tau^2 * g'' + 2 * tau * g' + (g - g*) = 0
    Solution for error e = g - g* at normalized time h = dt / tau:
        e(h) = (e0 + (v0 * tau + e0) * h) * exp(-h)
        v(h) = (v0 - (v0 * tau + e0) * h / tau) * exp(-h)
    """

    def __init__(
        self,
        *,
        initial_xy: tuple[float, float] = (0.5, 0.5),
        tau_ms: float = 45.0,
        settle_pos_eps: float = 0.008,
        settle_vel_eps: float = 0.08,  # normalized screen units per second
    ) -> None:
        self.tau_s = max(0.005, float(tau_ms) / 1000.0)
        self.settle_pos_eps = max(1e-4, float(settle_pos_eps))
        self.settle_vel_eps = max(1e-4, float(settle_vel_eps))
        ix, iy = _clamp01(initial_xy[0]), _clamp01(initial_xy[1])
        self._x0 = ix
        self._y0 = iy
        self._vx0 = 0.0
        self._vy0 = 0.0
        self._tx = ix
        self._ty = iy
        self._t0_ms = 0.0
        self._initialized = False

    @property
    def target_xy(self) -> tuple[float, float]:
        return (self._tx, self._ty)

    def _eval_axis(self, p0: float, v0: float, target: float, dt_s: float) -> tuple[float, float]:
        if dt_s <= 0.0:
            return p0, v0
        tau = self.tau_s
        h = dt_s / tau
        e0 = p0 - target
        decay = math.exp(-h)
        c = v0 * tau + e0
        pos = target + (e0 + c * h) * decay
        vel = (v0 - (c / tau) * h) * decay
        return _clamp01(pos), vel

    def state_at(self, now_ms: float) -> tuple[tuple[float, float], tuple[float, float], bool]:
        if not self._initialized:
            return (self._x0, self._y0), (0.0, 0.0), False
        dt_s = max(0.0, (float(now_ms) - self._t0_ms) / 1000.0)
        x, vx = self._eval_axis(self._x0, self._vx0, self._tx, dt_s)
        y, vy = self._eval_axis(self._y0, self._vy0, self._ty, dt_s)
        dist = math.hypot(x - self._tx, y - self._ty)
        speed = math.hypot(vx, vy)
        is_saccading = (dist > self.settle_pos_eps) or (speed > self.settle_vel_eps)
        return (x, y), (vx, vy), is_saccading

    def set_target(self, gx: float, gy: float, now_ms: float) -> None:
        if self._initialized:
            (x, y), (vx, vy), _ = self.state_at(now_ms)
            self._x0, self._y0 = x, y
            self._vx0, self._vy0 = vx, vy
        self._tx = _clamp01(gx)
        self._ty = _clamp01(gy)
        self._t0_ms = float(now_ms)
        self._initialized = True

    def advance_to(self, now_ms: float) -> tuple[float, float]:
        pos, _, _ = self.state_at(now_ms)
        return pos

    def settle_time_ms(self, *, max_ms: float = 1200.0, step_ms: float = 10.0) -> float:
        """Estimate time until position and velocity settle within tolerances."""
        t = self._t0_ms
        end = self._t0_ms + float(max_ms)
        while t <= end:
            _, _, saccading = self.state_at(t)
            if not saccading:
                return max(0.0, t - self._t0_ms)
            t += step_ms
        return float(max_ms)


class GridSaliencyDetector:
    """Divisive-normalized spatial patch change detector gated against Theta(t)."""

    def __init__(
        self,
        *,
        cols: int = 4,
        rows: int = 3,
        sigma0: float = 55.0,
        gain: float = 0.68,
        min_abs_delta: float = 8.0,
        max_unbiased_u: float = 0.58,
    ) -> None:
        self.cols = max(1, int(cols))
        self.rows = max(1, int(rows))
        self.sigma0 = max(1e-3, float(sigma0))
        self.gain = float(gain)
        self.min_abs_delta = float(min_abs_delta)
        self.max_unbiased_u = max(0.0, min(1.0, float(max_unbiased_u)))
        self._prev_luma: list[float] | None = None

    def reset(self) -> None:
        self._prev_luma = None

    def update(
        self,
        grid_luma: Sequence[float],
        *,
        theta_now: float,
        u_floor: float = 0.12,
        attention_weights: Mapping[tuple[int, int], float] | None = None,
    ) -> tuple[tuple[int, int] | None, float, list[tuple[tuple[int, int], float]]]:
        """Return (best_cell, best_u, suppressed_gap_cells)."""
        n = self.cols * self.rows
        cur = [float(v) for v in grid_luma]
        if len(cur) != n:
            return None, 0.0, []
        if self._prev_luma is None:
            self._prev_luma = cur
            return None, 0.0, []

        deltas = [abs(cur[i] - self._prev_luma[i]) for i in range(n)]
        self._prev_luma = cur
        mean_delta = sum(deltas) / max(1, n)

        best_cell: tuple[int, int] | None = None
        best_u = 0.0
        suppressed: list[tuple[tuple[int, int], float]] = []

        for r in range(self.rows):
            for c in range(self.cols):
                idx = r * self.cols + c
                d = deltas[idx]
                if d < self.min_abs_delta:
                    continue
                w = float(attention_weights.get((c, r), 1.0)) if attention_weights else 1.0
                base_u = _clamp01((d / (self.sigma0 + mean_delta)) * self.gain)
                u_k = _clamp01(min(self.max_unbiased_u, base_u) * w)
                if u_k > best_u:
                    best_u = u_k
                    best_cell = (c, r)
                if u_floor < u_k <= theta_now:
                    suppressed.append(((c, r), u_k))

        suppressed.sort(key=lambda pair: -pair[1])
        return best_cell, best_u, suppressed[:4]
