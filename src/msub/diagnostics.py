"""Diagnostic time-window clipper, closed-form dynamics SVG exporter, and causal report builder.

All functionality uses Python stdlib only and operates offline on live or archived TraceRecord streams.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
import html
import json
from pathlib import Path
import re
from typing import Any

from msub.contracts.signals import SignalEnvelope, SignalKind
from msub.core.dynamics import P_MIN, ValveParams, kappa_at, presence, theta, urgency, vitality
from msub.core.trace import TraceRecord, envelope_state_dict

DAY_MS = 24 * 3_600_000
HOUR_MS = 3_600_000
MIN_MS = 60_000
DEFAULT_START_SIM_MS = 21 * HOUR_MS + 40 * MIN_MS
_BASELINE_VITALITY_EPS = 1e-6

SUBSYSTEM_META: tuple[tuple[str, str, str], ...] = (
    ("sensory_text", "文字感官", "#22D3EE"),
    ("sensory_vision", "视觉感官", "#38BDF8"),
    ("sensory_audio", "听觉感官", "#2DD4BF"),
    ("memory", "记忆", "#34D399"),
    ("reasoning", "推理流", "#A78BFA"),
    ("intention", "临时意图", "#60A5FA"),
    ("policy", "行为准则", "#F472B6"),
    ("drive", "长期倾向", "#FBBF24"),
    ("action", "动作", "#FB7185"),
)
SUBSYSTEM_COLORS: dict[str, str] = {k: c for k, _, c in SUBSYSTEM_META}
SUBSYSTEM_LABELS: dict[str, str] = {k: lbl for k, lbl, _ in SUBSYSTEM_META}


def _normalize_source(raw: Any) -> str:
    s = str(raw or "")
    if s == "sensory":
        return "sensory_text"
    if s == "consciousness":
        return "reasoning"
    return s

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|sec|m|min|h|hr)?\s*$", re.IGNORECASE)
_SIM_DAY_TIME_RE = re.compile(r"^\s*day\s*(\d+)\s+(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$", re.IGNORECASE)
_HMS_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$")
_WALL_DT_RE = re.compile(
    r"^\s*(\d{4}-\d{2}-\d{2})[T\s](\d{1,2}):(\d{2})(?::(\d{2}))?\s*$"
)
_PROFILE_NOTE_RE = re.compile(r"档位=([^\s·]+)")
_SESSION_NOTE_RE = re.compile(r"session=([A-Za-z0-9_-]+)")
_REASON_LABELS: dict[str, str] = {
    "below_threshold": "低于阈值",
    "same_source_signal": "同源回环抑制",
    "recent_exclusion": "刚编码保护期",
    "refractory_cooldown": "召回不应期冷却",
}
_ANOMALY_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
_VALID_SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")


def format_sim_time(ms: int, *, with_day: bool = True) -> str:
    """Format simulation ms as 'Day N HH:MM:SS' or 'HH:MM:SS'."""
    total = max(0, int(ms))
    day = (total // DAY_MS) + 1
    rem = total % DAY_MS
    hh = rem // HOUR_MS
    mm = (rem % HOUR_MS) // MIN_MS
    ss = (rem % MIN_MS) // 1000
    return f"Day {day} {hh:02d}:{mm:02d}:{ss:02d}" if with_day else f"{hh:02d}:{mm:02d}:{ss:02d}"


def format_wall_time(wall_ms: int | None, *, with_date: bool = True) -> str:
    if wall_ms is None:
        return "—"
    dt = datetime.fromtimestamp(int(wall_ms) / 1000.0)
    return dt.strftime("%Y-%m-%d %H:%M:%S") if with_date else dt.strftime("%H:%M:%S")


def format_duration(ms: int) -> str:
    s = max(0.0, float(ms) / 1000.0)
    if s < 60.0:
        return f"{s:.1f}s" if s < 10.0 else f"{int(round(s))}s"
    m = int(s // 60)
    rem_s = int(round(s - m * 60))
    if m < 60:
        return f"{m}m{rem_s:02d}s" if rem_s else f"{m}m"
    h = m // 60
    rem_m = m % 60
    return f"{h}h{rem_m:02d}m"


def _truncate(text: str, limit: int = 42) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s if len(s) <= limit else s[: max(1, limit - 1)] + "…"


def _parse_kind(raw: Any) -> SignalKind:
    s = str(raw or "custom")
    try:
        return SignalKind(s)
    except ValueError:
        return SignalKind.CUSTOM


def envelope_from_state_dict(state: Mapping[str, Any]) -> SignalEnvelope:
    """Reconstruct a SignalEnvelope preserving exact dynamics parameters."""
    raw_payload = state.get("payload")
    payload = dict(raw_payload) if isinstance(raw_payload, Mapping) else {"text": str(raw_payload or "")}
    tk = state.get("tau_kappa_ms")
    so = state.get("stage_onset_ms")
    lf = state.get("last_fired_ms")
    tu = state.get("tau_u_ms")
    aid = state.get("anchor_id")
    return SignalEnvelope(
        signal_id=str(state.get("signal_id", "")),
        source=_normalize_source(state.get("source", "")),
        kind=_parse_kind(state.get("kind")),
        onset_ms=int(state.get("onset_ms", 0)),
        p0=float(state.get("p0", 0.0)),
        u0=float(state.get("u0", 0.0)),
        tau_p_ms=float(state.get("tau_p_ms", 0.0)),
        tau_r_ms=float(state.get("tau_r_ms", 0.0)),
        kappa=float(state.get("kappa", 0.0)),
        tau_kappa_ms=float(tk) if tk is not None else None,
        stage_onset_ms=int(so) if so is not None else None,
        payload=payload,
        fired_count=int(state.get("fired_count", 0)),
        last_fired_ms=int(lf) if lf is not None else None,
        tau_u_ms=float(tu) if tu is not None else None,
        min_refire_interval_ms=int(state.get("min_refire_interval_ms", 0) or 0),
        anchor_id=str(aid) if aid is not None else None,
    )


def _params_from_dict(data: Mapping[str, Any], fallback: ValveParams = ValveParams()) -> ValveParams:
    return ValveParams(
        u_floor=float(data.get("u_floor", fallback.u_floor)),
        beta=float(data.get("beta", fallback.beta)),
        theta_max=float(data.get("theta_max", fallback.theta_max)),
        p_min=float(data.get("p_min", fallback.p_min)),
    )


def load_trace_jsonl(path: str | Path) -> list[TraceRecord]:
    """Read a JSONL trace file safely, skipping blank lines or a truncated trailing write."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Trace file not found: {p}")
    records: list[TraceRecord] = []
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    last_idx = len(lines) - 1
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError:
            # Safely tolerate a partial line still being appended to a live session file.
            if idx == last_idx:
                continue
            continue
        if isinstance(obj, Mapping):
            records.append(TraceRecord.from_dict(obj))
    return records


def write_trace_jsonl(records: Sequence[TraceRecord], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(r.to_dict(), ensure_ascii=False, allow_nan=False)
        for r in records
    ]
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return p


def summarize_records(
    records: Sequence[TraceRecord],
    *,
    source_id: str = "",
    kind: str = "session",
    path: Path | None = None,
) -> dict[str, Any]:
    if not records:
        return {
            "id": source_id,
            "kind": kind,
            "path": str(path) if path is not None else "",
            "record_count": 0,
            "broadcast_count": 0,
            "start_ms": DEFAULT_START_SIM_MS,
            "end_ms": DEFAULT_START_SIM_MS,
            "duration_ms": 0,
            "wall_start_ms": None,
            "wall_end_ms": None,
            "profile_hint": "",
            "session_hint": source_id,
            "has_diag": False,
        }

    times = [r.timestamp_ms for r in records]
    start_ms = min(times)
    end_ms = max(times)
    walls = [int(r.wall_ms) for r in records if r.wall_ms is not None]
    broadcast_count = sum(1 for r in records if r.event_type == "IGNITION_BROADCAST")
    has_diag = any(r.event_type.startswith("DIAG_") for r in records)

    profile_hint = ""
    session_hint = source_id
    for r in records[:20]:
        if r.event_type == "NOTE":
            msg = str(r.data.get("message", ""))
            mp = _PROFILE_NOTE_RE.search(msg)
            if mp and not profile_hint:
                profile_hint = mp.group(1)
            ms = _SESSION_NOTE_RE.search(msg)
            if ms and not source_id:
                session_hint = ms.group(1)
            meta = r.data.get("clip_meta")
            if isinstance(meta, Mapping):
                if not profile_hint and meta.get("profile_name"):
                    profile_hint = str(meta["profile_name"])
                if meta.get("session_id"):
                    session_hint = str(meta["session_id"])

    return {
        "id": source_id,
        "kind": kind,
        "path": str(path) if path is not None else "",
        "record_count": len(records),
        "broadcast_count": broadcast_count,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": max(0, end_ms - start_ms),
        "wall_start_ms": min(walls) if walls else None,
        "wall_end_ms": max(walls) if walls else None,
        "profile_hint": profile_hint,
        "session_hint": session_hint,
        "has_diag": has_diag,
    }


def list_diagnostic_sources(data_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    """List session JSONL logs and saved diagnostic clips under a profile data_dir."""
    base = Path(data_dir)
    sessions_out: list[dict[str, Any]] = []
    sdir = base / "sessions"
    if sdir.is_dir():
        for p in sdir.glob("*.jsonl"):
            if not p.is_file() or not _VALID_SOURCE_ID_RE.fullmatch(p.stem):
                continue
            try:
                recs = load_trace_jsonl(p)
                info = summarize_records(recs, source_id=p.stem, kind="session", path=p)
                info["mtime"] = int(p.stat().st_mtime * 1000)
                sessions_out.append(info)
            except OSError:
                continue
    sessions_out.sort(key=lambda d: (d.get("wall_end_ms") or 0, d.get("mtime") or 0), reverse=True)

    clips_out: list[dict[str, Any]] = []
    cdir = base / "clips"
    if cdir.is_dir():
        for child in cdir.iterdir():
            if not child.is_dir() or not _VALID_SOURCE_ID_RE.fullmatch(child.name):
                continue
            clip_jsonl = child / "clip.jsonl"
            if not clip_jsonl.is_file():
                continue
            try:
                recs = load_trace_jsonl(clip_jsonl)
                info = summarize_records(recs, source_id=child.name, kind="clip", path=clip_jsonl)
                info["mtime"] = int(clip_jsonl.stat().st_mtime * 1000)
                manifest_path = child / "manifest.json"
                if manifest_path.is_file():
                    try:
                        man = json.loads(manifest_path.read_text(encoding="utf-8"))
                        if isinstance(man, Mapping):
                            info["anomaly_count"] = int(man.get("anomaly_count", 0))
                    except (OSError, ValueError):
                        pass
                clips_out.append(info)
            except OSError:
                continue
    clips_out.sort(key=lambda d: (d.get("wall_end_ms") or 0, d.get("mtime") or 0), reverse=True)
    return {"sessions": sessions_out, "clips": clips_out}


def parse_duration_ms(spec: str | int | float) -> int:
    """Parse durations like '30s', '3m', '5min', '1.5h', '120000ms', or plain seconds."""
    if isinstance(spec, (int, float)):
        return max(0, int(round(float(spec) * 1000.0)))
    raw = str(spec or "").strip()
    m = _DURATION_RE.fullmatch(raw)
    if not m:
        raise ValueError(f"无法解析时长：{spec!r}（示例：90s、3m、1.5h、5000ms）")
    val = float(m.group(1))
    unit = (m.group(2) or "s").lower()
    if unit == "ms":
        return max(0, int(round(val)))
    if unit in ("s", "sec"):
        return max(0, int(round(val * 1000.0)))
    if unit in ("m", "min"):
        return max(0, int(round(val * 60_000.0)))
    if unit in ("h", "hr"):
        return max(0, int(round(val * 3_600_000.0)))
    raise ValueError(f"不支持的时间单位：{unit}")


def _parse_sim_spec(spec: str | int, min_t: int) -> int:
    if isinstance(spec, int):
        return spec
    raw = str(spec).strip()
    if not raw:
        raise ValueError("空的模拟时间参数")
    if raw.startswith("+"):
        return min_t + parse_duration_ms(raw[1:])
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    md = _SIM_DAY_TIME_RE.fullmatch(raw)
    if md:
        day = max(1, int(md.group(1)))
        hh, mm, ss = int(md.group(2)), int(md.group(3)), int(md.group(4) or 0)
        return (day - 1) * DAY_MS + hh * HOUR_MS + mm * MIN_MS + ss * 1000
    mh = _HMS_RE.fullmatch(raw)
    if mh:
        base_day = max(0, min_t // DAY_MS)
        hh, mm, ss = int(mh.group(1)), int(mh.group(2)), int(mh.group(3) or 0)
        return base_day * DAY_MS + hh * HOUR_MS + mm * MIN_MS + ss * 1000
    raise ValueError(f"无法解析模拟时间：{spec!r}（支持 ms 整数、+30s、HH:MM:SS、Day N HH:MM:SS）")


def _parse_wall_spec_ms(spec: str, ref_wall_ms: int) -> int:
    raw = str(spec).strip()
    if not raw:
        raise ValueError("空的真实时间参数")
    if re.fullmatch(r"\d{11,}", raw):
        return int(raw)
    mw = _WALL_DT_RE.fullmatch(raw)
    if mw:
        date_s, hh, mm, ss = mw.group(1), int(mw.group(2)), int(mw.group(3)), int(mw.group(4) or 0)
        dt = datetime.strptime(f"{date_s} {hh:02d}:{mm:02d}:{ss:02d}", "%Y-%m-%d %H:%M:%S")
        return int(dt.timestamp() * 1000.0)
    mh = _HMS_RE.fullmatch(raw)
    if mh:
        ref_dt = datetime.fromtimestamp(ref_wall_ms / 1000.0)
        dt = ref_dt.replace(
            hour=int(mh.group(1)),
            minute=int(mh.group(2)),
            second=int(mh.group(3) or 0),
            microsecond=0,
        )
        return int(dt.timestamp() * 1000.0)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return int(dt.timestamp() * 1000.0)
    except ValueError as exc:
        raise ValueError(f"无法解析真实时间：{spec!r}（示例：11:35、11:35:20、2026-12-29 11:35:00）") from exc


def _wall_to_sim_ms(anchored: Sequence[tuple[int, int]], target_wall_ms: int) -> int:
    # anchored is sorted by wall_ms: list of (wall_ms, sim_ms)
    if target_wall_ms <= anchored[0][0]:
        return anchored[0][1]
    if target_wall_ms >= anchored[-1][0]:
        return anchored[-1][1]
    lo, hi = 0, len(anchored) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if anchored[mid][0] <= target_wall_ms:
            lo = mid
        else:
            hi = mid
    w0, s0 = anchored[lo]
    w1, s1 = anchored[hi]
    if w1 <= w0:
        return s0
    ratio = (target_wall_ms - w0) / float(w1 - w0)
    return int(round(s0 + (s1 - s0) * ratio))


def resolve_clip_window(
    records: Sequence[TraceRecord],
    *,
    start_spec: str | int | None = None,
    end_spec: str | int | None = None,
    last_spec: str | int | None = None,
    wall_start_spec: str | None = None,
    wall_end_spec: str | None = None,
    default_last_ms: int = 300_000,
) -> tuple[int, int]:
    """Resolve user-friendly sim/wall/relative window specs to integer (start_ms, end_ms)."""
    if not records:
        return DEFAULT_START_SIM_MS, DEFAULT_START_SIM_MS
    times = [r.timestamp_ms for r in records]
    min_t, max_t = min(times), max(times)

    if wall_start_spec is not None or wall_end_spec is not None:
        anchored = sorted(
            ((int(r.wall_ms), int(r.timestamp_ms)) for r in records if r.wall_ms is not None),
            key=lambda p: p[0],
        )
        if not anchored:
            raise ValueError("该会话记录不包含真实挂钟时间戳 wall_ms，请改用 --last 或 --from/--to")
        ref_wall = anchored[-1][0]
        if wall_end_spec is not None:
            end_ms = _wall_to_sim_ms(anchored, _parse_wall_spec_ms(wall_end_spec, ref_wall))
        elif end_spec is not None:
            end_ms = _parse_sim_spec(end_spec, min_t)
        else:
            end_ms = max_t
        if wall_start_spec is not None:
            start_ms = _wall_to_sim_ms(anchored, _parse_wall_spec_ms(wall_start_spec, ref_wall))
        elif last_spec is not None:
            start_ms = max(min_t, end_ms - parse_duration_ms(last_spec))
        else:
            start_ms = min_t
    elif start_spec is not None or end_spec is not None:
        end_ms = _parse_sim_spec(end_spec, min_t) if end_spec is not None else max_t
        if start_spec is not None:
            start_ms = _parse_sim_spec(start_spec, min_t)
        elif last_spec is not None:
            start_ms = max(min_t, end_ms - parse_duration_ms(last_spec))
        else:
            start_ms = min_t
    elif last_spec is not None:
        dur = parse_duration_ms(last_spec)
        end_ms = max_t
        start_ms = max(min_t, end_ms - dur)
    else:
        end_ms = max_t
        start_ms = max(min_t, end_ms - max(0, int(default_last_ms)))

    start_ms = max(min_t, min(max_t, int(start_ms)))
    end_ms = max(min_t, min(max_t, int(end_ms)))
    if start_ms > end_ms:
        start_ms, end_ms = end_ms, start_ms
    return start_ms, end_ms


@dataclass
class ClipSlice:
    """Self-contained slice of a TraceLog with exact physics baseline folded at start_ms."""

    start_ms: int
    end_ms: int
    session_id: str
    profile_name: str
    baseline_params: ValveParams
    baseline_envelopes: list[SignalEnvelope]
    records: list[TraceRecord]
    wall_start_ms: int | None = None
    wall_end_ms: int | None = None
    anomalies: list[dict[str, Any]] = field(default_factory=list)


def slice_trace(
    records: Sequence[TraceRecord],
    start_ms: int,
    end_ms: int,
    *,
    session_id: str = "",
    profile_name: str = "",
) -> ClipSlice:
    """Fold all state strictly before start_ms into a lossless baseline snapshot plus [start_ms, end_ms] records."""
    start_i = int(start_ms)
    end_i = max(start_i, int(end_ms))

    active_params = ValveParams()
    dynamics_version: int | None = None
    live_states: dict[str, dict[str, Any]] = {}
    pending_llm_ctx: dict[int, TraceRecord] = {}

    in_window: list[TraceRecord] = []
    for rec in records:
        if rec.event_type == "TRACE_META" and rec.timestamp_ms <= end_i:
            dv = rec.data.get("dynamics_version")
            if dv is not None:
                dynamics_version = int(dv)
        if rec.timestamp_ms < start_i:
            et = rec.event_type
            d = rec.data
            if et == "PARAMS_CHANGED":
                active_params = _params_from_dict(d, active_params)
            elif et in ("SIGNAL_EMITTED", "ENVELOPE_UPDATED"):
                sid = str(d.get("signal_id", ""))
                if sid:
                    # Copy without stale _baseline_snapshot marker so re-slicing stays clean.
                    clean = dict(d)
                    clean.pop("_baseline_snapshot", None)
                    live_states[sid] = clean
            elif et == "SIGNAL_REMOVED":
                sid = str(d.get("signal_id", ""))
                live_states.pop(sid, None)
            elif et == "DIAG_LLM_CONTEXT":
                gid = d.get("gen_id")
                if gid is not None:
                    pending_llm_ctx[int(gid)] = rec
            elif et == "DIAG_LLM_COMPLETE":
                gid = d.get("gen_id")
                if gid is not None:
                    pending_llm_ctx.pop(int(gid), None)
        elif rec.timestamp_ms <= end_i:
            in_window.append(rec)

    # Identify gen_ids whose context originated before start_ms but finish or emit inside the slice.
    referenced_gids: set[int] = set()
    for rec in in_window:
        if rec.event_type == "DIAG_LLM_COMPLETE":
            gid = rec.data.get("gen_id")
            if gid is not None:
                referenced_gids.add(int(gid))
        elif rec.event_type == "SIGNAL_EMITTED":
            pl = rec.data.get("payload")
            if isinstance(pl, Mapping) and pl.get("gen_id") is not None:
                referenced_gids.add(int(pl["gen_id"]))

    cand_map = {sid: envelope_from_state_dict(st) for sid, st in live_states.items()}
    baseline_envs: list[SignalEnvelope] = []
    for env in cand_map.values():
        if vitality(env, start_i, env_map=cand_map) > _BASELINE_VITALITY_EPS:
            baseline_envs.append(env)
    baseline_envs.sort(key=lambda e: (e.onset_ms, e.signal_id))

    walls_in = [int(r.wall_ms) for r in in_window if r.wall_ms is not None]
    wall_start = min(walls_in) if walls_in else None
    wall_end = max(walls_in) if walls_in else None

    if not session_id or not profile_name:
        for r in records[:20]:
            if r.event_type == "NOTE":
                msg = str(r.data.get("message", ""))
                if not session_id:
                    ms = _SESSION_NOTE_RE.search(msg)
                    if ms:
                        session_id = ms.group(1)
                if not profile_name:
                    mp = _PROFILE_NOTE_RE.search(msg)
                    if mp:
                        profile_name = mp.group(1)

    folded: list[TraceRecord] = []
    seq = 0

    def _push(et: str, ts: int, data: dict[str, Any], wall_ms: int | None = None) -> None:
        nonlocal seq
        seq += 1
        folded.append(TraceRecord(seq=seq, event_type=et, timestamp_ms=int(ts), data=data, wall_ms=wall_ms))

    _push(
        "NOTE",
        start_i,
        {
            "message": (
                f"诊断切片基线（{format_sim_time(start_i)} ~ {format_sim_time(end_i)}，"
                f"继承活跃/潜伏信号 {len(baseline_envs)} 个）"
            ),
            "clip_meta": {
                "start_ms": start_i,
                "end_ms": end_i,
                "session_id": session_id,
                "profile_name": profile_name,
                "baseline_count": len(baseline_envs),
                "wall_start_ms": wall_start,
                "wall_end_ms": wall_end,
            },
        },
        wall_ms=wall_start,
    )
    if dynamics_version is not None:
        _push(
            "TRACE_META",
            start_i,
            {"dynamics_version": dynamics_version, "_baseline_snapshot": True},
            wall_ms=wall_start,
        )
    _push(
        "PARAMS_CHANGED",
        start_i,
        {
            "u_floor": float(active_params.u_floor),
            "beta": float(active_params.beta),
            "theta_max": float(active_params.theta_max),
            "p_min": float(active_params.p_min),
            "_baseline_snapshot": True,
        },
        wall_ms=wall_start,
    )
    for env in baseline_envs:
        st_dict = envelope_state_dict(env)
        st_dict["_baseline_snapshot"] = True
        _push("SIGNAL_EMITTED", start_i, st_dict, wall_ms=wall_start)

    for gid, ctx_rec in sorted(pending_llm_ctx.items()):
        if gid in referenced_gids:
            ctx_data = dict(ctx_rec.data)
            ctx_data["_baseline_snapshot"] = True
            _push("DIAG_LLM_CONTEXT", start_i, ctx_data, wall_ms=ctx_rec.wall_ms)

    for rec in in_window:
        # Skip duplicate baseline NOTE/PARAMS if re-slicing an already sliced clip at exact same start.
        if rec.data.get("_baseline_snapshot") and rec.timestamp_ms == start_i:
            continue
        _push(rec.event_type, rec.timestamp_ms, dict(rec.data), wall_ms=rec.wall_ms)

    clip = ClipSlice(
        start_ms=start_i,
        end_ms=end_i,
        session_id=session_id,
        profile_name=profile_name,
        baseline_params=active_params,
        baseline_envelopes=baseline_envs,
        records=folded,
        wall_start_ms=wall_start,
        wall_end_ms=wall_end,
    )
    clip.anomalies = detect_anomalies(clip)
    return clip


def _build_timeline_model(clip: ClipSlice) -> dict[str, Any]:
    """Build versioned signal history matching trace-mirror.js for exact Python dynamics sampling."""
    signals: dict[str, dict[str, Any]] = {}
    param_hist: list[tuple[int, ValveParams]] = [(clip.start_ms - 1000, clip.baseline_params)]

    for rec in clip.records:
        t = rec.timestamp_ms
        et = rec.event_type
        d = rec.data
        if et == "PARAMS_CHANGED":
            pr = _params_from_dict(d, param_hist[-1][1])
            if param_hist and param_hist[-1][0] == t:
                param_hist[-1] = (t, pr)
            else:
                param_hist.append((t, pr))
        elif et in ("SIGNAL_EMITTED", "ENVELOPE_UPDATED"):
            sid = str(d.get("signal_id", ""))
            if not sid:
                continue
            env = envelope_from_state_dict(d)
            entry = signals.get(sid)
            if entry is None:
                entry = {
                    "id": sid,
                    "source": env.source,
                    "kind": env.kind.value,
                    "created_at": t,
                    "removed_at": None,
                    "versions": [],
                }
                signals[sid] = entry
            entry["versions"].append((t, env))
        elif et == "SIGNAL_REMOVED":
            sid = str(d.get("signal_id", ""))
            entry = signals.get(sid)
            if entry is not None and entry["removed_at"] is None:
                entry["removed_at"] = t

    return {"signals": list(signals.values()), "param_hist": param_hist}


def _last_le(arr: Sequence[tuple[int, Any]], t: int) -> Any:
    lo, hi, ans = 0, len(arr) - 1, -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid][0] <= t:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return arr[ans][1] if ans >= 0 else None


def sample_clip_dynamics(clip: ClipSlice, *, uniform_points: int = 260) -> dict[str, Any]:
    """Sample exact continuous P/U/kappa/Theta trajectories across [start_ms, end_ms]."""
    model = _build_timeline_model(clip)
    signals = model["signals"]
    param_hist = model["param_hist"]

    t0, t1 = clip.start_ms, clip.end_ms
    span = max(1, t1 - t0)
    grid: set[int] = {t0, t1}
    if uniform_points >= 2:
        for i in range(uniform_points):
            grid.add(t0 + int(round((i * span) / float(uniform_points - 1))))
    for rec in clip.records:
        if t0 <= rec.timestamp_ms <= t1:
            grid.add(rec.timestamp_ms)
            if rec.timestamp_ms > t0:
                grid.add(rec.timestamp_ms - 1)
    ts = sorted(grid)

    sys_keys = [k for k, _, _ in SUBSYSTEM_META]
    u_series: dict[str, list[float]] = {k: [] for k in sys_keys}
    p_series: dict[str, list[float]] = {k: [] for k in sys_keys}
    k_series: dict[str, list[float]] = {k: [] for k in ("intention", "policy", "drive", "reasoning")}
    theta_series: list[float] = []
    ufloor_series: list[float] = []

    for t in ts:
        pr: ValveParams = _last_le(param_hist, t) or clip.baseline_params
        live_envs: list[SignalEnvelope] = []
        u_max: dict[str, float] = {k: 0.0 for k in sys_keys}
        p_max: dict[str, float] = {k: 0.0 for k in sys_keys}
        k_max: dict[str, float] = {k: 0.0 for k in k_series}

        for sig in signals:
            if t < sig["created_at"]:
                continue
            if sig["removed_at"] is not None and t >= sig["removed_at"]:
                continue
            env: SignalEnvelope | None = _last_le(sig["versions"], t)
            if env is None:
                continue
            live_envs.append(env)

        env_map_t = {e.signal_id: e for e in live_envs}
        for env in live_envs:
            src = env.source
            if src in u_max:
                u_val = urgency(env, t)
                p_val = presence(env, t, env_map=env_map_t, p_min=pr.p_min)
                if u_val > u_max[src]:
                    u_max[src] = u_val
                if p_val > p_max[src]:
                    p_max[src] = p_val
            if src in k_max:
                k_val = kappa_at(env, t)
                if k_val > k_max[src]:
                    k_max[src] = k_val

        th_val, _ = theta(live_envs, t, pr)
        theta_series.append(th_val)
        ufloor_series.append(pr.u_floor)
        for k in sys_keys:
            u_series[k].append(u_max[k])
            p_series[k].append(p_max[k])
        for k in k_series:
            k_series[k].append(k_max[k])

    return {
        "ts": ts,
        "theta": theta_series,
        "u_floor": ufloor_series,
        "u": u_series,
        "p": p_series,
        "kappa": k_series,
    }


def detect_anomalies(clip: ClipSlice) -> list[dict[str, Any]]:
    """Scan a ClipSlice for actionable root-cause clues."""
    anomalies: list[dict[str, Any]] = []
    model = _build_timeline_model(clip)
    signals = model["signals"]

    # Track sensory firings and veto transitions.
    sensory_emitted: dict[str, tuple[int, str, str]] = {}
    sensory_fired: set[str] = set()
    prev_withdrawn: dict[str, bool] = {}

    for rec in clip.records:
        et = rec.event_type
        d = rec.data
        t = rec.timestamp_ms
        if et == "SIGNAL_EMITTED" and not d.get("_baseline_snapshot"):
            sid = str(d.get("signal_id", ""))
            kind = str(d.get("kind", ""))
            pl = d.get("payload") if isinstance(d.get("payload"), Mapping) else {}
            if kind == "sensory_onset":
                ch = str(pl.get("stimulus_kind") or pl.get("channel") or "").lower()
                if pl.get("delivery_error"):
                    anomalies.append(
                        {
                            "kind": "delivery_error",
                            "severity": "high",
                            "timestamp_ms": t,
                            "title": "外显投递失败",
                            "detail": _truncate(str(pl.get("text", "")), 140),
                            "signal_id": sid,
                        }
                    )
                elif ch in ("dialog", "env", "work"):
                    sensory_emitted[sid] = (t, ch, str(pl.get("text", "")))
                if int(d.get("fired_count", 0)) >= 1:
                    sensory_fired.add(sid)
            if kind == "volition":
                prev_withdrawn[sid] = bool(pl.get("withdrawn"))

        elif et == "IGNITION_BROADCAST":
            fid = str(d.get("focus_id", ""))
            if fid:
                sensory_fired.add(fid)

        elif et == "ENVELOPE_UPDATED":
            sid = str(d.get("signal_id", ""))
            kind = str(d.get("kind", ""))
            pl = d.get("payload") if isinstance(d.get("payload"), Mapping) else {}
            if kind == "sensory_onset" and int(d.get("fired_count", 0)) >= 1:
                sensory_fired.add(sid)
            if kind == "volition":
                now_wd = bool(pl.get("withdrawn"))
                if now_wd and not prev_withdrawn.get(sid, False):
                    by = str(pl.get("interrupted_by") or "未知信号")
                    anomalies.append(
                        {
                            "kind": "volition_vetoed",
                            "severity": "medium",
                            "timestamp_ms": t,
                            "title": "外显意向在刹车窗内被撤回",
                            "detail": f"撤回内容：{_truncate(str(pl.get('text', '')), 80)}（拦截来源：{by}）",
                            "signal_id": sid,
                        }
                    )
                prev_withdrawn[sid] = now_wd

        elif et == "SUBSYSTEM_ERROR":
            anomalies.append(
                {
                    "kind": "subsystem_error",
                    "severity": "high",
                    "timestamp_ms": t,
                    "title": f"子系统异常：{d.get('source', '?')}",
                    "detail": _truncate(str(d.get("error", "")), 160),
                }
            )

        elif et == "DIAG_MEMORY_RETRIEVAL":
            outcome = str(d.get("outcome", ""))
            if outcome in ("rejected_margin", "no_eligible_hits", "recheck_ineligible"):
                thr = float(d.get("threshold", 0.0))
                top = d.get("top_candidates") or []
                near_hit = None
                blocked_hit = None
                for c in top:
                    if not isinstance(c, Mapping):
                        continue
                    reason = c.get("reject_reason")
                    score = float(c.get("score", 0.0))
                    if reason in ("refractory_cooldown", "recent_exclusion") and blocked_hit is None:
                        blocked_hit = c
                    elif score >= thr * 0.80 and near_hit is None:
                        near_hit = c
                if outcome == "rejected_margin" or near_hit is not None or blocked_hit is not None:
                    picked = near_hit or blocked_hit or (top[0] if top else {})
                    reason_lbl = _REASON_LABELS.get(str(picked.get("reject_reason") or ""), outcome)
                    anomalies.append(
                        {
                            "kind": "memory_near_miss",
                            "severity": "medium",
                            "timestamp_ms": t,
                            "title": f"记忆差点召回但未发出（{outcome}）",
                            "detail": (
                                f"查询「{_truncate(str(d.get('query', '')), 36)}」 · "
                                f"margin={d.get('margin')} (阈值 {d.get('min_margin')}) · "
                                f"候选 score={picked.get('score')} [{reason_lbl}] "
                                f"「{_truncate(str(picked.get('text', '')), 48)}」"
                            ),
                            "broadcast_id": d.get("broadcast_id"),
                        }
                    )

        elif et == "DIAG_LLM_COMPLETE":
            err = d.get("error")
            emitted_n = int(d.get("emitted_clauses", 0))
            interrupted = bool(d.get("interrupted"))
            if err or (emitted_n == 0 and not interrupted):
                anomalies.append(
                    {
                        "kind": "empty_or_failed_llm",
                        "severity": "high" if err else "medium",
                        "timestamp_ms": t,
                        "title": "推理流生成异常" if err else "推理流本轮零输出",
                        "detail": str(err) if err else f"gen_id={d.get('gen_id')} 未解析出任何 <thought>/<volition>",
                        "broadcast_id": d.get("trigger_broadcast_id"),
                    }
                )

        elif et == "DIAG_LLM_CONTEXT" and not d.get("_baseline_snapshot"):
            expired_titles: list[str] = []
            env_map_now: dict[str, SignalEnvelope] = {}
            env_map_prev: dict[str, SignalEnvelope] = {}
            pairs: list[tuple[dict[str, Any], SignalEnvelope, SignalEnvelope]] = []
            for sig in signals:
                if t < sig["created_at"]:
                    continue
                if sig["removed_at"] is not None and t >= sig["removed_at"]:
                    continue
                env_now: SignalEnvelope | None = _last_le(sig["versions"], t)
                env_prev: SignalEnvelope | None = _last_le(sig["versions"], t - 15_000)
                if env_now is None or env_prev is None:
                    continue
                env_map_now[env_now.signal_id] = env_now
                env_map_prev[env_prev.signal_id] = env_prev
                pairs.append((sig, env_now, env_prev))
            for sig, env_now, env_prev in pairs:
                p_now = presence(env_now, t, env_map=env_map_now)
                p_prev = presence(env_prev, t - 15_000, env_map=env_map_prev)
                if p_now <= P_MIN < p_prev:
                    txt = _truncate(str(env_now.payload.get("text", "")), 28)
                    expired_titles.append(f"{sig['id']}({txt})")
            if expired_titles:
                anomalies.append(
                    {
                        "kind": "context_just_expired",
                        "severity": "low",
                        "timestamp_ms": t,
                        "title": "Prompt 组装前 15s 内有信号刚退潮",
                        "detail": "刚滑出 P>P_MIN 视野：" + "、".join(expired_titles[:4]),
                        "broadcast_id": d.get("trigger_broadcast_id"),
                    }
                )

    for sid, (emit_t, ch, txt) in sorted(sensory_emitted.items(), key=lambda kv: kv[1][0]):
        if sid not in sensory_fired and (clip.end_ms - emit_t) >= 1500:
            anomalies.append(
                {
                    "kind": "suppressed_sensory",
                    "severity": "medium",
                    "timestamp_ms": emit_t,
                    "title": f"外部感官未越线点火（{ch}）",
                    "detail": f"{sid}「{_truncate(txt, 60)}」在切片内未超过实时门槛 Θ(t)",
                    "signal_id": sid,
                }
            )

    anomalies.sort(
        key=lambda a: (
            _ANOMALY_SEVERITY_ORDER.get(str(a.get("severity", "low")), 9),
            int(a.get("timestamp_ms", 0)),
        )
    )
    return anomalies


def _polyline_points(
    ts: Sequence[int],
    vals: Sequence[float],
    x_fn: Any,
    y_fn: Any,
) -> str:
    return " ".join(f"{x_fn(t):.1f},{y_fn(v):.1f}" for t, v in zip(ts, vals))


def render_dynamics_svg(clip: ClipSlice, *, title: str | None = None, standalone: bool = True) -> str:
    """Render a crisp 4-track continuous dynamics + behavioral swimlane SVG (zero external deps)."""
    W, H = 1280, 860
    pad_l, pad_r = 76, 28
    plot_w = W - pad_l - pad_r
    t0 = clip.start_ms
    t1 = clip.end_ms
    span = max(1, t1 - t0)

    samples = sample_clip_dynamics(clip, uniform_points=260)
    ts = samples["ts"]

    def x_of(t: int) -> float:
        clamped = max(t0, min(t1, int(t)))
        return pad_l + ((clamped - t0) / float(span)) * plot_w

    # Vertical bands
    u_top, u_h = 84, 210
    p_top, p_h = 330, 150
    k_top, k_h = 516, 118
    lane_top, lane_h = 668, 136
    row_h = lane_h / 4.0

    def y_norm(val: float, top: float, h: float) -> float:
        v = max(0.0, min(1.0, float(val)))
        return top + h - v * h

    bcasts = [r for r in clip.records if r.event_type == "IGNITION_BROADCAST"]
    vetoes = [
        r for r in clip.records
        if r.event_type == "ENVELOPE_UPDATED"
        and r.data.get("kind") == "volition"
        and isinstance(r.data.get("payload"), Mapping)
        and r.data["payload"].get("withdrawn")
    ]
    interrupts = [r for r in clip.records if r.event_type == "STREAM_INTERRUPTED"]
    recalls = [r for r in clip.records if r.event_type == "DIAG_MEMORY_RETRIEVAL"]

    svg_title = title or f"MSub 动力学与行为切片 · {clip.session_id or 'session'}"
    sim_span_txt = f"{format_sim_time(t0)} ~ {format_sim_time(t1)} ({format_duration(t1 - t0)})"
    wall_span_txt = (
        f"墙钟 {format_wall_time(clip.wall_start_ms)} ~ {format_wall_time(clip.wall_end_ms, with_date=False)}"
        if clip.wall_start_ms is not None
        else "无墙钟锚点"
    )
    params = clip.baseline_params
    stats_txt = (
        f"广播 {len(bcasts)} · 刹车撤回 {len(vetoes)} · 打断 {len(interrupts)} · "
        f"异常线索 {len(clip.anomalies)} · U_floor={params.u_floor:.2f} β={params.beta:.2f}"
    )

    xmlns_attr = ' xmlns="http://www.w3.org/2000/svg"' if standalone else ""
    parts: list[str] = [
        f'<svg{xmlns_attr} viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">',
        "<style>",
        "text{font-family:ui-sans-serif,-apple-system,'Microsoft YaHei UI',sans-serif;}",
        ".mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#0B1120"/>',
        f'<text x="24" y="34" fill="#F1F5F9" font-size="18" font-weight="700">{html.escape(svg_title)}</text>',
        f'<text x="24" y="56" fill="#94A3B8" font-size="12" class="mono">{html.escape(sim_span_txt)}  |  {html.escape(wall_span_txt)}</text>',
        f'<text x="{W - pad_r}" y="56" text-anchor="end" fill="#7DD3FC" font-size="12" class="mono">{html.escape(stats_txt)}</text>',
    ]

    # Grid X ticks (6–8 clean ticks)
    tick_count = 7
    for i in range(tick_count + 1):
        tk = t0 + int(round((i * span) / float(tick_count)))
        tx = x_of(tk)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{u_top}" x2="{tx:.1f}" y2="{lane_top + lane_h}" stroke="#1E293B" stroke-width="1"/>'
        )
        lbl = format_sim_time(tk, with_day=False)
        parts.append(
            f'<text x="{tx:.1f}" y="{lane_top + lane_h + 18}" text-anchor="middle" fill="#64748B" font-size="11" class="mono">{lbl}</text>'
        )

    # Panel boxes + Y grids
    def _panel_frame(top: float, h: float, heading: str, sub: str) -> None:
        parts.append(
            f'<rect x="{pad_l}" y="{top}" width="{plot_w}" height="{h}" rx="6" fill="#0F172A" stroke="#1E293B" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l + 8}" y="{top - 8}" fill="#E2E8F0" font-size="12" font-weight="600">{html.escape(heading)}</text>'
        )
        parts.append(
            f'<text x="{pad_l + plot_w}" y="{top - 8}" text-anchor="end" fill="#64748B" font-size="11">{html.escape(sub)}</text>'
        )
        for v in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = y_norm(v, top, h)
            parts.append(
                f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" stroke="#1E293B" stroke-dasharray="2,4" stroke-width="0.9"/>'
            )
            if v in (0.0, 0.5, 1.0):
                parts.append(
                    f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748B" font-size="10" class="mono">{v:.1f}</text>'
                )

    # Track 1: U(t) vs Theta(t)
    _panel_frame(u_top, u_h, "① 竞争张力 U(t) 与动态门槛 Θ(t)", "实线=各子系统最大 U(t) · 粗虚线=Θ(t) · 圆点=越线广播")
    uf_pts = _polyline_points(ts, samples["u_floor"], x_of, lambda v: y_norm(v, u_top, u_h))
    parts.append(
        f'<polyline fill="none" stroke="#475569" stroke-width="1.1" stroke-dasharray="3,4" points="{uf_pts}"/>'
    )
    for key, _lbl, col in SUBSYSTEM_META:
        vals = samples["u"][key]
        if any(v > 0.002 for v in vals):
            pts = _polyline_points(ts, vals, x_of, lambda v: y_norm(v, u_top, u_h))
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.8" stroke-opacity="0.9" points="{pts}"/>')
    th_pts = _polyline_points(ts, samples["theta"], x_of, lambda v: y_norm(v, u_top, u_h))
    parts.append(
        f'<polyline fill="none" stroke="#F8FAFC" stroke-width="2.2" stroke-dasharray="6,4" points="{th_pts}"/>'
    )
    for br in bcasts:
        bx = x_of(br.timestamp_ms)
        bu = float(br.data.get("u", 0.0))
        by = y_norm(bu, u_top, u_h)
        src = _normalize_source(br.data.get("focus_source", ""))
        bcol = SUBSYSTEM_COLORS.get(src, "#E2E8F0")
        bn = br.data.get("broadcast_id", "")
        parts.append(
            f'<line x1="{bx:.1f}" y1="{u_top}" x2="{bx:.1f}" y2="{u_top + u_h}" stroke="{bcol}" stroke-opacity="0.18" stroke-width="1"/>'
        )
        parts.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4.5" fill="{bcol}" stroke="#0B1120" stroke-width="1.2"/>')
        parts.append(
            f'<text x="{bx:.1f}" y="{max(u_top + 12, by - 7):.1f}" text-anchor="middle" fill="{bcol}" font-size="9" class="mono">#{bn}</text>'
        )
    for ir in interrupts:
        ix = x_of(ir.timestamp_ms)
        parts.append(
            f'<line x1="{ix:.1f}" y1="{u_top}" x2="{ix:.1f}" y2="{u_top + u_h}" stroke="#F59E0B" stroke-width="1.3" stroke-dasharray="2,2"/>'
        )
        parts.append(f'<text x="{ix + 2:.1f}" y="{u_top + 14}" fill="#FBBF24" font-size="10">⚡</text>')
    for vr in vetoes:
        vx = x_of(vr.timestamp_ms)
        parts.append(
            f'<line x1="{vx:.1f}" y1="{u_top}" x2="{vx:.1f}" y2="{u_top + u_h}" stroke="#F472B6" stroke-width="1.5" stroke-dasharray="3,2"/>'
        )
        parts.append(f'<text x="{vx:.1f}" y="{u_top + u_h - 6}" text-anchor="middle" fill="#F472B6" font-size="10">VETO</text>')

    # Track 2: P(t) Stage Presence
    _panel_frame(p_top, p_h, "② 舞台在场余音 P(t)", f"可见性截止线 P_MIN={P_MIN:.2f}")
    pmin_y = y_norm(P_MIN, p_top, p_h)
    parts.append(
        f'<line x1="{pad_l}" y1="{pmin_y:.1f}" x2="{pad_l + plot_w}" y2="{pmin_y:.1f}" stroke="#64748B" stroke-dasharray="2,3" stroke-width="1"/>'
    )
    for key, _lbl, col in SUBSYSTEM_META:
        vals = samples["p"][key]
        if any(v > 0.002 for v in vals):
            pts = _polyline_points(ts, vals, x_of, lambda v: y_norm(v, p_top, p_h))
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.6" stroke-opacity="0.88" points="{pts}"/>')

    # Track 3: kappa(t)
    _panel_frame(k_top, k_h, "③ 潜伏挂念张力 κ(t)", "意图 · 准则 · 长期倾向 · 未决默念")
    for key in ("intention", "policy", "drive", "reasoning"):
        vals = samples["kappa"][key]
        if any(v > 0.002 for v in vals):
            col = SUBSYSTEM_COLORS[key]
            pts = _polyline_points(ts, vals, x_of, lambda v: y_norm(v, k_top, k_h))
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.7" stroke-opacity="0.92" points="{pts}"/>')

    # Track 4: Behavioral Swimlanes
    parts.append(
        f'<rect x="{pad_l}" y="{lane_top}" width="{plot_w}" height="{lane_h}" rx="6" fill="#0F172A" stroke="#1E293B" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{pad_l + 8}" y="{lane_top - 8}" fill="#E2E8F0" font-size="12" font-weight="600">④ 行为与因果事件泳道</text>'
    )
    lane_names = ("外部感知", "记忆检索", "推理流", "准则·动作")
    for i, lname in enumerate(lane_names):
        ly = lane_top + i * row_h
        if i > 0:
            parts.append(
                f'<line x1="{pad_l}" y1="{ly:.1f}" x2="{pad_l + plot_w}" y2="{ly:.1f}" stroke="#1E293B" stroke-width="1"/>'
            )
        parts.append(
            f'<text x="{pad_l - 8}" y="{ly + row_h / 2 + 4:.1f}" text-anchor="end" fill="#94A3B8" font-size="11">{lname}</text>'
        )

    last_label_x = [-1e9, -1e9, -1e9, -1e9]

    def _lane_mark(lane_idx: int, t: int, col: str, label: str, *, hollow: bool = False) -> None:
        lx = x_of(t)
        ly = lane_top + lane_idx * row_h + row_h / 2
        if hollow:
            parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="4" fill="#0F172A" stroke="{col}" stroke-width="1.5"/>')
        else:
            parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="4" fill="{col}"/>')
        if label and lx - last_label_x[lane_idx] >= 68:
            parts.append(
                f'<text x="{lx + 6:.1f}" y="{ly + 4:.1f}" fill="{col}" font-size="10">{html.escape(_truncate(label, 10))}</text>'
            )
            last_label_x[lane_idx] = lx

    for rec in clip.records:
        et = rec.event_type
        d = rec.data
        if d.get("_baseline_snapshot"):
            continue
        if et == "SIGNAL_EMITTED":
            kind = str(d.get("kind", ""))
            pl = d.get("payload") if isinstance(d.get("payload"), Mapping) else {}
            txt = str(pl.get("text", ""))
            if kind == "sensory_onset":
                _lane_mark(0, rec.timestamp_ms, SUBSYSTEM_COLORS["sensory_text"], txt)
            elif kind == "memory_echo":
                _lane_mark(1, rec.timestamp_ms, SUBSYSTEM_COLORS["memory"], txt)
            elif kind == "thought":
                _lane_mark(2, rec.timestamp_ms, SUBSYSTEM_COLORS["reasoning"], "思:" + txt, hollow=True)
            elif kind == "volition":
                _lane_mark(2, rec.timestamp_ms, SUBSYSTEM_COLORS["reasoning"], "意:" + txt)
        elif et == "DIAG_MEMORY_RETRIEVAL":
            oc = str(d.get("outcome", ""))
            if oc in ("rejected_margin", "no_eligible_hits", "recheck_ineligible"):
                _lane_mark(1, rec.timestamp_ms, "#64748B", "未召回", hollow=True)
        elif et == "ACTION_OUTPUT":
            tool = str(d.get("tool") or "")
            txt = f"工具:{tool}" if tool else str(d.get("text", ""))
            _lane_mark(3, rec.timestamp_ms, SUBSYSTEM_COLORS["action"], txt)
        elif et == "DIAG_POLICY_DECISION":
            _lane_mark(3, rec.timestamp_ms, SUBSYSTEM_COLORS["policy"], str(d.get("action", "policy")), hollow=True)
        elif et == "DIAG_INTENTION_DECISION":
            _lane_mark(3, rec.timestamp_ms, SUBSYSTEM_COLORS["intention"], str(d.get("action", "intent")), hollow=True)

    # Compact legend strip at bottom
    lx_cur = pad_l
    legend_y = H - 16
    for key, lbl, col in SUBSYSTEM_META:
        parts.append(f'<circle cx="{lx_cur + 5}" cy="{legend_y - 4}" r="4" fill="{col}"/>')
        parts.append(f'<text x="{lx_cur + 14}" y="{legend_y}" fill="#94A3B8" font-size="11">{lbl}</text>')
        lx_cur += 26 + len(lbl) * 12 + 12
    parts.append(f'<text x="{W - pad_r}" y="{legend_y}" text-anchor="end" fill="#475569" font-size="10">MSub Diagnostic Clipper</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _group_causal_rounds(clip: ClipSlice) -> list[dict[str, Any]]:
    bcasts: list[dict[str, Any]] = []
    by_bid: dict[int, dict[str, Any]] = {}
    llm_by_gen: dict[int, dict[str, Any]] = {}
    unassigned_diag: list[TraceRecord] = []

    for rec in clip.records:
        et = rec.event_type
        d = rec.data
        if et == "IGNITION_BROADCAST":
            bid = int(d.get("broadcast_id", len(bcasts) + 1))
            item = {
                "broadcast_id": bid,
                "timestamp_ms": rec.timestamp_ms,
                "wall_ms": rec.wall_ms,
                "data": d,
                "memory": [],
                "policy": [],
                "intention": [],
                "llm_contexts": [],
                "llm_completes": [],
                "outputs": [],
                "emitted": [],
            }
            bcasts.append(item)
            by_bid[bid] = item
        elif et == "DIAG_MEMORY_RETRIEVAL":
            bid = d.get("broadcast_id")
            if isinstance(bid, int) and bid in by_bid:
                by_bid[bid]["memory"].append(d)
            else:
                unassigned_diag.append(rec)
        elif et == "DIAG_POLICY_DECISION":
            bid = d.get("broadcast_id")
            if isinstance(bid, int) and bid in by_bid:
                by_bid[bid]["policy"].append(d)
            else:
                unassigned_diag.append(rec)
        elif et == "DIAG_INTENTION_DECISION":
            bid = d.get("broadcast_id")
            if isinstance(bid, int) and bid in by_bid:
                by_bid[bid]["intention"].append(d)
            else:
                unassigned_diag.append(rec)
        elif et == "DIAG_LLM_CONTEXT":
            bid = d.get("trigger_broadcast_id")
            gid = d.get("gen_id")
            if isinstance(bid, int) and bid in by_bid:
                by_bid[bid]["llm_contexts"].append(d)
                if gid is not None:
                    llm_by_gen[int(gid)] = by_bid[bid]
            elif gid is not None:
                # Carried over baseline context; link when complete arrives.
                llm_by_gen[int(gid)] = {"_ctx_only": d}
        elif et == "DIAG_LLM_COMPLETE":
            bid = d.get("trigger_broadcast_id")
            gid = d.get("gen_id")
            target = by_bid.get(int(bid)) if bid is not None else None
            if target is None and gid is not None:
                cand = llm_by_gen.get(int(gid))
                if cand is not None and "broadcast_id" in cand:
                    target = cand
            if target is not None:
                target["llm_completes"].append(d)
            else:
                unassigned_diag.append(rec)
        elif et == "ACTION_OUTPUT":
            bid = d.get("broadcast_id")
            if isinstance(bid, int) and bid in by_bid:
                by_bid[bid]["outputs"].append(d)
        elif et == "SIGNAL_EMITTED" and not d.get("_baseline_snapshot"):
            pl = d.get("payload") if isinstance(d.get("payload"), Mapping) else {}
            gid = pl.get("gen_id")
            if gid is not None and int(gid) in llm_by_gen and "emitted" in llm_by_gen[int(gid)]:
                llm_by_gen[int(gid)]["emitted"].append(d)

    return bcasts


def build_report_md(clip: ClipSlice, *, svg_filename: str = "dynamics.svg") -> str:
    """Build a structured Markdown diagnostic report ready for humans or LLM root-cause review."""
    lines: list[str] = []
    bcasts = _group_causal_rounds(clip)
    mem_diags = [r for r in clip.records if r.event_type == "DIAG_MEMORY_RETRIEVAL"]
    vetoes = [
        r for r in clip.records
        if r.event_type == "ENVELOPE_UPDATED"
        and r.data.get("kind") == "volition"
        and isinstance(r.data.get("payload"), Mapping)
        and r.data["payload"].get("withdrawn")
    ]
    interrupts = [r for r in clip.records if r.event_type == "STREAM_INTERRUPTED"]

    lines.append(f"# MSub 诊断切片报告（{clip.session_id or 'session'}）")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 档位 / 会话 | `{clip.profile_name or '-'}` / `{clip.session_id or '-'}` |")
    lines.append(
        f"| 模拟时间窗 | `{format_sim_time(clip.start_ms)}` ~ `{format_sim_time(clip.end_ms)}`（{format_duration(clip.end_ms - clip.start_ms)}） |"
    )
    if clip.wall_start_ms is not None:
        lines.append(
            f"| 真实时间窗 | `{format_wall_time(clip.wall_start_ms)}` ~ `{format_wall_time(clip.wall_end_ms, with_date=False)}` |"
        )
    p = clip.baseline_params
    lines.append(f"| 起点阀值参数 | `u_floor={p.u_floor:.2f}`, `beta={p.beta:.2f}`, `theta_max={p.theta_max:.2f}`, `p_min={p.p_min:.2f}` |")
    lines.append(
        f"| 统计概览 | 记录 {len(clip.records)} 条 · 基线信号 {len(clip.baseline_envelopes)} 个 · 广播 {len(bcasts)} 次 · 记忆检索 {len(mem_diags)} 次 · 撤回 {len(vetoes)} 次 · 打断 {len(interrupts)} 次 |"
    )
    lines.append("")
    lines.append(f"![动力学与行为时序图]({svg_filename})")
    lines.append("")

    # Anomalies
    lines.append("## 自动发现的问题与改进线索")
    lines.append("")
    if not clip.anomalies:
        lines.append("- 当前时间窗内未检测到明显异常线索。")
    else:
        for a in clip.anomalies:
            sev = str(a.get("severity", "low")).upper()
            ts = format_sim_time(int(a.get("timestamp_ms", clip.start_ms)), with_day=False)
            lines.append(f"- **[{sev}] `{ts}` {a.get('title', '')}**：{a.get('detail', '')}")
    lines.append("")

    # Baseline table
    lines.append("## 起点基线在场 / 潜伏信号")
    lines.append("")
    if not clip.baseline_envelopes:
        lines.append("- 起点无活跃或潜伏信号。")
    else:
        lines.append("| 信号 ID | 来源 / 类型 | P(t0) | U(t0) | κ(t0) | 内容摘要 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        base_env_map = {e.signal_id: e for e in clip.baseline_envelopes}
        for env in clip.baseline_envelopes:
            txt = _truncate(str(env.payload.get("text", "")), 64).replace("|", "\\|")
            lines.append(
                f"| `{env.signal_id}` | `{env.source}` / `{env.kind.value}` | "
                f"{presence(env, clip.start_ms, env_map=base_env_map):.3f} | {urgency(env, clip.start_ms):.3f} | "
                f"{kappa_at(env, clip.start_ms):.3f} | {txt} |"
            )
    lines.append("")

    # Causal round-by-round breakdown
    lines.append("## 逐轮点火与白盒因果详单")
    lines.append("")
    if not bcasts:
        lines.append("- 切片内无点火广播事件。")
    for br in bcasts:
        d = br["data"]
        bid = br["broadcast_id"]
        ts = format_sim_time(br["timestamp_ms"], with_day=False)
        wall = f" · {format_wall_time(br['wall_ms'], with_date=False)}" if br["wall_ms"] is not None else ""
        src = _normalize_source(d.get("focus_source", ""))
        kind = str(d.get("focus_kind", ""))
        ftxt = _truncate(str(d.get("focus_text", "")), 120)
        lines.append(f"### 广播 #{bid} · `{ts}`{wall} · `{src}` / `{kind}`")
        lines.append("")
        lines.append(
            f"- **焦点**：`{d.get('focus_id', '')}` — {ftxt}  \n"
            f"- **竞争态势**：`U={float(d.get('u', 0.0)):.3f}` vs `Θ={float(d.get('theta', 0.0)):.3f}` · `stage_p_sum={float(d.get('stage_p_sum', 0.0)):.3f}` · 在场信号：{len(d.get('stage_ids') or [])} 个"
        )
        cands = d.get("candidates_digest") or []
        if cands:
            top_c = sorted(cands, key=lambda c: -float(c.get("urgency_u", 0.0)))[:5]
            c_desc = "；".join(
                f"`{c.get('signal_id')}`(U={float(c.get('urgency_u', 0)):.3f}, P={float(c.get('presence_p', 0)):.2f}, κ={float(c.get('kappa', 0)):.2f})"
                for c in top_c
            )
            lines.append(f"- **同场竞价 Top5**：{c_desc}")

        for md in br["memory"]:
            lines.append(
                f"- **记忆检索**：`{md.get('mode')}` → **`{md.get('outcome')}`** "
                f"（pool={md.get('pool_size')}, margin={md.get('margin')}/{md.get('min_margin')}, thr={md.get('threshold')}）"
            )
            for cand in (md.get("top_candidates") or [])[:3]:
                rl = _REASON_LABELS.get(str(cand.get("reject_reason") or ""), "通过")
                lines.append(
                    f"  - 候选 `{cand.get('entry_id')}` score={cand.get('score')} [{rl}]：{_truncate(str(cand.get('text', '')), 68)}"
                )

        for pd in br["policy"]:
            lines.append(f"- **准则裁判**：`{pd.get('action')}` — {_truncate(str(pd.get('rule', '')), 90)}")

        for idg in br["intention"]:
            lines.append(
                f"- **意图裁判**：`{idg.get('action')}` — {_truncate(str(idg.get('goal', '')), 90)}"
            )

        for out in br["outputs"]:
            if out.get("tool"):
                lines.append(f"- **动作输出（工具）**：`{out.get('tool')}` → `{_truncate(str(out.get('text', '')), 120)}`")
            else:
                ch = str(out.get("channel") or "local")
                lines.append(f"- **动作输出（外显 → `{ch}`）**：{out.get('text', '')}")

        for em in br["emitted"]:
            pl = em.get("payload") if isinstance(em.get("payload"), Mapping) else {}
            lines.append(f"- **意识产出** `{em.get('kind')}`：{pl.get('text', '')}")

        for lctx in br["llm_contexts"]:
            lines.append("")
            lines.append(f"<details><summary>展开 LLM 实际输入 Prompt（gen_id={lctx.get('gen_id')}）</summary>")
            lines.append("")
            for m in lctx.get("messages") or []:
                role = str(m.get("role", ""))
                content = str(m.get("content", ""))
                lines.append(f"**[{role}]**")
                lines.append("```text")
                lines.append(content)
                lines.append("```")
            lines.append("</details>")

        for lcmp in br["llm_completes"]:
            started = lcmp.get("started_ms")
            first = lcmp.get("first_chunk_ms")
            ended = lcmp.get("ended_ms")
            ttft = f"{int(first) - int(started)}ms" if started is not None and first is not None else "—"
            dur = f"{int(ended) - int(started)}ms" if started is not None and ended is not None else "—"
            lines.append("")
            lines.append(
                f"<details><summary>展开 LLM 原始流式输出（gen_id={lcmp.get('gen_id')}, TTFT={ttft}, 耗时={dur}, clauses={lcmp.get('emitted_clauses')}, interrupted={lcmp.get('interrupted')}）</summary>"
            )
            lines.append("")
            if lcmp.get("error"):
                lines.append(f"**错误**：`{lcmp.get('error')}`")
            lines.append("```text")
            lines.append(str(lcmp.get("raw_output", "")))
            lines.append("```")
            lines.append("</details>")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def build_report_html(clip: ClipSlice, svg_markup: str) -> str:
    """Build a self-contained offline HTML5 diagnostic report with zero external URLs."""
    # Strip xmlns URL when embedding SVG directly in HTML5 so the report has zero http:// strings.
    inline_svg = re.sub(r'\s+xmlns="[^"]+"', "", svg_markup, count=1)
    bcasts = _group_causal_rounds(clip)
    params = clip.baseline_params

    anomaly_html = ""
    if not clip.anomalies:
        anomaly_html = '<div class="card muted">当前时间窗内未检测到明显异常线索。</div>'
    else:
        cards: list[str] = []
        for a in clip.anomalies:
            sev = html.escape(str(a.get("severity", "low")))
            ts = html.escape(format_sim_time(int(a.get("timestamp_ms", clip.start_ms)), with_day=False))
            cards.append(
                f'<div class="anomaly sev-{sev}">'
                f'<div class="anom-head"><span class="badge">{sev.upper()}</span>'
                f'<span class="mono">{ts}</span> '
                f'<strong>{html.escape(str(a.get("title", "")))}</strong></div>'
                f'<div class="anom-body">{html.escape(str(a.get("detail", "")))}</div>'
                f"</div>"
            )
        anomaly_html = "\n".join(cards)

    base_rows: list[str] = []
    base_env_map = {e.signal_id: e for e in clip.baseline_envelopes}
    for env in clip.baseline_envelopes:
        base_rows.append(
            "<tr>"
            f'<td class="mono">{html.escape(env.signal_id)}</td>'
            f'<td class="mono">{html.escape(env.source)} / {html.escape(env.kind.value)}</td>'
            f'<td class="mono">{presence(env, clip.start_ms, env_map=base_env_map):.3f}</td>'
            f'<td class="mono">{urgency(env, clip.start_ms):.3f}</td>'
            f'<td class="mono">{kappa_at(env, clip.start_ms):.3f}</td>'
            f"<td>{html.escape(_truncate(str(env.payload.get('text', '')), 90))}</td>"
            "</tr>"
        )
    baseline_html = (
        '<table class="tbl"><thead><tr><th>ID</th><th>来源 / 类型</th><th>P(t0)</th><th>U(t0)</th><th>κ(t0)</th><th>摘要</th></tr></thead><tbody>'
        + "".join(base_rows)
        + "</tbody></table>"
        if base_rows
        else '<div class="card muted">起点无活跃或潜伏信号。</div>'
    )

    round_blocks: list[str] = []
    for br in bcasts:
        d = br["data"]
        bid = br["broadcast_id"]
        ts = html.escape(format_sim_time(br["timestamp_ms"], with_day=False))
        wall = f" · {html.escape(format_wall_time(br['wall_ms'], with_date=False))}" if br["wall_ms"] is not None else ""
        raw_src = _normalize_source(d.get("focus_source", ""))
        src = html.escape(raw_src)
        col = SUBSYSTEM_COLORS.get(raw_src, "#94A3B8")
        parts: list[str] = [
            f'<div class="round" style="border-left-color:{col}">',
            f'<div class="round-head"><strong style="color:{col}">广播 #{bid}</strong> '
            f'<span class="mono">{ts}{wall}</span> '
            f'<span class="pill">{src} / {html.escape(str(d.get("focus_kind", "")))}</span> '
            f'<span class="mono">U={float(d.get("u", 0)):.3f} / Θ={float(d.get("theta", 0)):.3f}</span></div>',
            f'<div class="round-focus"><strong>{html.escape(str(d.get("focus_id", "")))}</strong>：{html.escape(str(d.get("focus_text", "")))}</div>',
        ]
        for md in br["memory"]:
            cand_items = "".join(
                f'<li><span class="mono">{html.escape(str(c.get("entry_id")))}</span> '
                f'score={c.get("score")} '
                f'[{html.escape(_REASON_LABELS.get(str(c.get("reject_reason") or ""), "通过"))}] '
                f'{html.escape(_truncate(str(c.get("text", "")), 80))}</li>'
                for c in (md.get("top_candidates") or [])[:4]
            )
            parts.append(
                f'<div class="sub-box"><strong>记忆检索</strong> · '
                f'<code>{html.escape(str(md.get("outcome")))}</code> '
                f'(pool={md.get("pool_size")}, margin={md.get("margin")}/{md.get("min_margin")}, thr={md.get("threshold")})'
                f'{("<ul>" + cand_items + "</ul>") if cand_items else ""}</div>'
            )
        for pd in br["policy"]:
            parts.append(
                f'<div class="sub-box"><strong>准则裁判</strong> · '
                f'<code>{html.escape(str(pd.get("action")))}</code> '
                f'{html.escape(str(pd.get("rule", "")))}</div>'
            )
        for idg in br["intention"]:
            parts.append(
                f'<div class="sub-box"><strong>意图裁判</strong> · '
                f'<code>{html.escape(str(idg.get("action")))}</code> '
                f'{html.escape(str(idg.get("goal", "")))}</div>'
            )
        for out in br["outputs"]:
            tag = f"工具:{out.get('tool')}" if out.get("tool") else f"外显→{out.get('channel') or 'local'}"
            parts.append(
                f'<div class="sub-box out"><strong>{html.escape(tag)}</strong>：{html.escape(str(out.get("text", "")))}</div>'
            )
        for lctx in br["llm_contexts"]:
            msg_html = "".join(
                f'<div class="msg"><div class="msg-role">[{html.escape(str(m.get("role", "")))}]</div>'
                f'<pre>{html.escape(str(m.get("content", "")))}</pre></div>'
                for m in lctx.get("messages") or []
            )
            parts.append(
                f'<details><summary>展开 LLM 输入 Prompt（gen_id={html.escape(str(lctx.get("gen_id")))}）</summary>{msg_html}</details>'
            )
        for lcmp in br["llm_completes"]:
            started = lcmp.get("started_ms")
            first = lcmp.get("first_chunk_ms")
            ended = lcmp.get("ended_ms")
            ttft = f"{int(first) - int(started)}ms" if started is not None and first is not None else "—"
            dur = f"{int(ended) - int(started)}ms" if started is not None and ended is not None else "—"
            err_html = f'<div class="err">{html.escape(str(lcmp.get("error")))}</div>' if lcmp.get("error") else ""
            parts.append(
                f'<details><summary>展开 LLM 原始流式输出（gen_id={html.escape(str(lcmp.get("gen_id")))}, TTFT={ttft}, 耗时={dur}, clauses={lcmp.get("emitted_clauses")}）</summary>'
                f'{err_html}<pre>{html.escape(str(lcmp.get("raw_output", "")))}</pre></details>'
            )
        parts.append("</div>")
        round_blocks.append("\n".join(parts))

    sim_label = f"{format_sim_time(clip.start_ms)} ~ {format_sim_time(clip.end_ms)} ({format_duration(clip.end_ms - clip.start_ms)})"
    wall_label = (
        f"{format_wall_time(clip.wall_start_ms)} ~ {format_wall_time(clip.wall_end_ms, with_date=False)}"
        if clip.wall_start_ms is not None
        else "无墙钟锚点"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MSub 诊断切片报告 · {html.escape(clip.session_id or 'clip')}</title>
<style>
  :root {{ --bg:#080d1a; --card:#0f172a; --line:#1e293b; --fg:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --warn:#f59e0b; --err:#fb7185; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:20px; background:var(--bg); color:var(--fg); font-family:ui-sans-serif,-apple-system,'Microsoft YaHei UI',sans-serif; font-size:14px; line-height:1.5; }}
  .wrap {{ max-width:1320px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }}
  .header {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 20px; }}
  .header h1 {{ margin:0 0 6px; font-size:19px; }}
  .meta {{ color:var(--muted); font-size:12px; display:flex; flex-wrap:wrap; gap:14px; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
  .svg-box {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:10px; overflow-x:auto; }}
  .svg-box svg {{ display:block; width:100%; height:auto; }}
  h2 {{ margin:8px 0 4px; font-size:15px; color:var(--accent); }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .muted {{ color:var(--muted); }}
  .anomaly {{ background:var(--card); border:1px solid var(--line); border-left:4px solid var(--warn); border-radius:8px; padding:10px 12px; margin-bottom:8px; }}
  .anomaly.sev-high {{ border-left-color:var(--err); }}
  .anomaly.sev-low {{ border-left-color:#64748b; }}
  .anom-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:4px; }}
  .anom-body {{ color:var(--muted); font-size:13px; }}
  .badge {{ font-size:11px; padding:1px 6px; border-radius:4px; background:#1e293b; color:var(--fg); font-weight:600; }}
  .tbl {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:13px; }}
  .tbl th, .tbl td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
  .tbl th {{ color:var(--muted); background:#131c31; font-weight:600; }}
  .round {{ background:var(--card); border:1px solid var(--line); border-left:4px solid var(--accent); border-radius:10px; padding:12px 14px; margin-bottom:10px; }}
  .round-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:6px; font-size:13px; }}
  .round-focus {{ margin-bottom:8px; }}
  .pill {{ background:#1e293b; padding:1px 8px; border-radius:999px; font-size:12px; color:#cbd5e1; }}
  .sub-box {{ background:#111a2e; border:1px solid var(--line); border-radius:7px; padding:7px 10px; margin:6px 0; font-size:13px; }}
  .sub-box.out {{ border-color:#4c1d2e; }}
  .sub-box ul {{ margin:4px 0 0; padding-left:18px; color:var(--muted); }}
  details {{ margin:6px 0; background:#0b1222; border:1px solid var(--line); border-radius:7px; padding:6px 10px; }}
  summary {{ cursor:pointer; color:var(--accent); font-size:12px; font-weight:600; }}
  .msg {{ margin-top:6px; }}
  .msg-role {{ font-size:11px; color:var(--muted); font-weight:600; }}
  pre {{ margin:4px 0; padding:8px; background:#060a14; border:1px solid #1e293b; border-radius:6px; white-space:pre-wrap; word-break:break-word; font-size:12px; max-height:420px; overflow-y:auto; color:#cbd5e1; }}
  .err {{ color:var(--err); font-weight:600; font-size:12px; margin-top:4px; }}
</style>
</head>
<body>
<div class="wrap">
  <section class="header">
    <h1>MSub 诊断切片报告</h1>
    <div class="meta">
      <span>档位：<strong class="mono">{html.escape(clip.profile_name or '-')}</strong></span>
      <span>会话：<strong class="mono">{html.escape(clip.session_id or '-')}</strong></span>
      <span>模拟窗：<strong class="mono">{html.escape(sim_label)}</strong></span>
      <span>墙钟：<strong class="mono">{html.escape(wall_label)}</strong></span>
      <span>参数：<strong class="mono">u_floor={params.u_floor:.2f} · beta={params.beta:.2f} · theta_max={params.theta_max:.2f}</strong></span>
      <span>异常线索：<strong>{len(clip.anomalies)}</strong></span>
    </div>
  </section>
  <section class="svg-box">{inline_svg}</section>
  <section><h2>自动发现的问题与改进线索</h2>{anomaly_html}</section>
  <section><h2>起点基线在场 / 潜伏信号（{len(clip.baseline_envelopes)}）</h2>{baseline_html}</section>
  <section><h2>逐轮点火与白盒因果详单（{len(bcasts)} 轮）</h2>{''.join(round_blocks) if round_blocks else '<div class="card muted">切片内无点火广播事件。</div>'}</section>
</div>
</body>
</html>
"""


def slice_to_track(clip: ClipSlice, *, name: str | None = None) -> dict[str, Any]:
    """Convert a diagnostic ClipSlice into a reproducible external Track JSON."""
    from msub.lab.tracks import MAX_TRACK_AT_MS, validate_track

    events: list[dict[str, Any]] = []
    for env in clip.baseline_envelopes:
        txt = str(env.payload.get("text", "")).strip()
        if not txt:
            continue
        if env.kind == SignalKind.LONG_TERM_DRIVE and env.kappa > 0.0:
            off = max(0, clip.start_ms - env.last_fired_ms) if env.last_fired_ms is not None else 0
            events.append({"at": 0, "type": "drive", "text": txt[:500], "last_fired_offset_ms": int(off)})
        elif env.kind == SignalKind.EPISODIC_INTENTION and env.kappa > 0.0:
            ev: dict[str, Any] = {"at": 0, "type": "intention", "text": str(env.payload.get("goal") or txt)[:500]}
            cue = env.payload.get("cue")
            if cue:
                ev["cue"] = str(cue)[:100]
            events.append(ev)

    for rec in clip.records:
        if rec.event_type != "SIGNAL_EMITTED" or rec.data.get("_baseline_snapshot"):
            continue
        if str(rec.data.get("kind", "")) != "sensory_onset":
            continue
        pl = rec.data.get("payload") if isinstance(rec.data.get("payload"), Mapping) else {}
        ch = str(pl.get("stimulus_kind") or pl.get("channel") or "").strip().lower()
        txt = str(pl.get("text", "")).strip()
        if not txt or ch not in ("dialog", "env", "work"):
            continue
        ev_type = "work_error" if ch == "work" else ch
        at_ms = min(MAX_TRACK_AT_MS, max(0, int(rec.timestamp_ms - clip.start_ms)))
        events.append({"at": at_ms, "type": ev_type, "text": txt[:500]})

    track_name = (name or f"复现切片 {clip.session_id or 'clip'} {format_sim_time(clip.start_ms, with_day=False)}").strip()[:80]
    raw_track: dict[str, Any] = {
        "name": track_name,
        "description": f"由诊断切片自动生成（{format_sim_time(clip.start_ms)} ~ {format_sim_time(clip.end_ms)}）",
        "settings": {
            "env_random": False,
            "params": {
                "u_floor": round(max(0.01, min(0.60, float(clip.baseline_params.u_floor))), 4),
                "beta": round(max(0.0, min(1.0, float(clip.baseline_params.beta))), 4),
            },
        },
        "events": events,
    }
    normalized, errors = validate_track(raw_track)
    if errors:
        raise ValueError(f"Generated track failed validation: {'; '.join(errors)}")
    return normalized


def save_clip_bundle(
    records: Sequence[TraceRecord],
    out_dir: str | Path,
    *,
    start_ms: int,
    end_ms: int,
    session_id: str = "",
    profile_name: str = "",
) -> dict[str, Any]:
    """Slice records and write clip.jsonl, dynamics.svg, report.md, report.html, repro_track.json, manifest.json."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    clip = slice_trace(records, start_ms, end_ms, session_id=session_id, profile_name=profile_name)

    clip_jsonl_path = write_trace_jsonl(clip.records, target / "clip.jsonl")
    svg_markup = render_dynamics_svg(clip, standalone=True)
    svg_path = target / "dynamics.svg"
    svg_path.write_text(svg_markup, encoding="utf-8")

    md_text = build_report_md(clip, svg_filename="dynamics.svg")
    md_path = target / "report.md"
    md_path.write_text(md_text, encoding="utf-8")

    html_text = build_report_html(clip, svg_markup)
    html_path = target / "report.html"
    html_path.write_text(html_text, encoding="utf-8")

    track = slice_to_track(clip)
    track_path = target / "repro_track.json"
    track_path.write_text(json.dumps(track, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest: dict[str, Any] = {
        "clip_id": target.name,
        "session_id": clip.session_id,
        "profile_name": clip.profile_name,
        "start_ms": clip.start_ms,
        "end_ms": clip.end_ms,
        "duration_ms": max(0, clip.end_ms - clip.start_ms),
        "wall_start_ms": clip.wall_start_ms,
        "wall_end_ms": clip.wall_end_ms,
        "record_count": len(clip.records),
        "baseline_count": len(clip.baseline_envelopes),
        "broadcast_count": sum(1 for r in clip.records if r.event_type == "IGNITION_BROADCAST"),
        "anomaly_count": len(clip.anomalies),
        "anomalies": clip.anomalies,
        "files": {
            "clip_jsonl": str(clip_jsonl_path),
            "dynamics_svg": str(svg_path),
            "report_md": str(md_path),
            "report_html": str(html_path),
            "repro_track": str(track_path),
        },
    }
    manifest_path = target / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
