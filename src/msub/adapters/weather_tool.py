"""Zero-dependency key-less Open-Meteo weather and life-alert tool."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
import json
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from msub.adapters.config import WeatherConfig

_MAX_GEO_CACHE = 64
_COORDS_RE = re.compile(r"^\s*(-?\d{1,2}(?:\.\d+)?)\s*[,，]\s*(-?\d{1,3}(?:\.\d+)?)\s*$")
_DAYS_RE = re.compile(r"\s*(\d)\s*(?:d|day|days|天)\s*$", re.IGNORECASE)
_LOCAL_ALIASES = frozenset({"", "now", "local", "today", "这里", "本地", "当前"})

_WMO_LABELS: dict[int, str] = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "冻雾",
    51: "毛毛雨",
    53: "小毛毛雨",
    55: "浓毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻小雨",
    67: "冻大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "米雪",
    80: "小阵雨",
    81: "中阵雨",
    82: "大阵雨",
    85: "小阵雪",
    86: "大阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴小冰雹",
    99: "雷阵雨伴强冰雹",
}


class WeatherToolError(RuntimeError):
    """Sanitized weather query error."""


def _get_json_sync(url: str, *, proxy_url: str | None = None, timeout: float = 15.0) -> dict[str, Any]:
    opener = (
        build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}))
        if proxy_url
        else build_opener()
    )
    req = Request(url, headers={"Accept": "application/json", "User-Agent": "MSubWeather/1.0"}, method="GET")
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(2 * 1024 * 1024)
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else {}
    except HTTPError as exc:
        exc.close()
        raise WeatherToolError(f"天气服务 HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError):
        raise WeatherToolError("天气服务网络请求失败或超时") from None
    except ValueError:
        raise WeatherToolError("天气服务返回了无效 JSON") from None


def _parse_weather_arg(raw: str, default_city: str) -> tuple[str | None, tuple[float, float] | None, int]:
    text = str(raw or "").strip()
    days = 3
    m_days = _DAYS_RE.search(text)
    if m_days is not None:
        days = max(1, min(7, int(m_days.group(1))))
        text = text[: m_days.start()].strip()

    if text.lower() in _LOCAL_ALIASES:
        text = str(default_city or "").strip()
    if not text:
        return None, None, days

    m_coords = _COORDS_RE.match(text)
    if m_coords is not None:
        lat = float(m_coords.group(1))
        lon = float(m_coords.group(2))
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            return None, (lat, lon), days
    return text, None, days


def _build_weather_alerts(current: Mapping[str, Any], daily: Mapping[str, Any]) -> list[str]:
    alerts: list[str] = []
    cur_code = int(current.get("weather_code") or 0)
    cur_precip = float(current.get("precipitation") or 0.0)
    cur_app = current.get("apparent_temperature")

    t_max = daily.get("temperature_2m_max") or []
    t_min = daily.get("temperature_2m_min") or []
    p_prob = daily.get("precipitation_probability_max") or []
    p_sum = daily.get("precipitation_sum") or []

    rain_today_or_tmr = (
        cur_precip > 0.0
        or cur_code >= 51
        or any(float(x or 0.0) >= 60.0 for x in p_prob[:2])
        or any(float(x or 0.0) >= 5.0 for x in p_sum[:2])
    )
    if rain_today_or_tmr:
        alerts.append("☔ 近期有降水或较高降雨概率，出门记得备伞")

    if len(t_max) >= 2 and len(t_min) >= 2:
        try:
            drop_max = float(t_max[0]) - float(t_max[1])
            drop_min = float(t_min[0]) - float(t_min[1])
            biggest_drop = max(drop_max, drop_min)
            if biggest_drop >= 5.0:
                alerts.append(f"🌡️ 骤降温预警：明日气温预计下降 {biggest_drop:.1f}°C，注意添衣保暖")
        except (TypeError, ValueError):
            pass

    if len(t_max) >= 1 and len(t_min) >= 1:
        try:
            diurnal = float(t_max[0]) - float(t_min[0])
            if diurnal >= 10.0:
                alerts.append(f"昼夜温差较大（{diurnal:.1f}°C），早晚注意增减衣物")
        except (TypeError, ValueError):
            pass

    if cur_app is not None:
        try:
            app_val = float(cur_app)
            if app_val <= 2.0:
                alerts.append(f"当前体感偏冷（{app_val:.1f}°C），注意保暖")
            elif app_val >= 34.0:
                alerts.append(f"当前体感闷热偏高（{app_val:.1f}°C），注意防暑补水")
        except (TypeError, ValueError):
            pass

    return alerts


class WeatherTool:
    """Async Open-Meteo real-time weather and temperature/rain alert tool."""

    def __init__(
        self,
        config: WeatherConfig | None = None,
        *,
        sleep: Callable[[int], Awaitable[None]] | None = None,
        http_get_json: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self._config = config if config is not None else WeatherConfig()
        self._sleep = sleep
        self._http_get_json = http_get_json
        self._geo_cache: OrderedDict[str, tuple[float, float, str]] = OrderedDict()

    async def _fetch_json(self, url: str) -> dict[str, Any]:
        if self._http_get_json is not None:
            return await asyncio.to_thread(self._http_get_json, url)
        return await asyncio.to_thread(
            _get_json_sync,
            url,
            proxy_url=self._config.proxy_url,
            timeout=self._config.timeout,
        )

    async def _geocode(self, city: str) -> tuple[float, float, str]:
        cache_key = city.strip().lower()
        cached = self._geo_cache.get(cache_key)
        if cached is not None:
            self._geo_cache.move_to_end(cache_key)
            return cached

        candidates = [city.strip()]
        if len(city.strip()) >= 3 and city.strip()[-1] in "市区县州":
            candidates.append(city.strip()[:-1])

        found: dict[str, Any] | None = None
        for cand in candidates:
            url = "https://geocoding-api.open-meteo.com/v1/search?" + urlencode(
                {"name": cand, "count": "3", "language": "zh", "format": "json"}
            )
            data = await self._fetch_json(url)
            results = data.get("results") or []
            if results and isinstance(results[0], dict):
                found = results[0]
                break

        if found is None:
            raise WeatherToolError(f"未找到城市『{city}』的地理坐标")

        lat = float(found["latitude"])
        lon = float(found["longitude"])
        name = str(found.get("name") or city).strip()
        admin1 = str(found.get("admin1") or "").strip()
        country = str(found.get("country") or "").strip()
        parts = [p for p in (name, admin1 if admin1 and admin1 != name else "", country) if p]
        label = "，".join(parts) if parts else name

        result = (lat, lon, label)
        self._geo_cache[cache_key] = result
        while len(self._geo_cache) > _MAX_GEO_CACHE:
            self._geo_cache.popitem(last=False)
        return result

    async def query(self, arg: str = "", _meta: dict[str, Any] | None = None) -> str:
        city, coords, days = _parse_weather_arg(arg, self._config.default_city)
        if coords is not None:
            lat, lon = coords
            loc_label = f"{lat:.2f}, {lon:.2f}"
        elif city:
            lat, lon, loc_label = await self._geocode(city)
        else:
            return "请提供城市名（例如：成都）或经纬度，或在 .env 中设置 MSUB_WEATHER_DEFAULT_CITY。"

        forecast_url = "https://api.open-meteo.com/v1/forecast?" + urlencode(
            {
                "latitude": f"{lat:.4f}",
                "longitude": f"{lon:.4f}",
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum",
                "timezone": "auto",
                "forecast_days": str(days),
            }
        )
        data = await self._fetch_json(forecast_url)
        current = data.get("current") if isinstance(data.get("current"), dict) else {}
        daily = data.get("daily") if isinstance(data.get("daily"), dict) else {}
        tz_name = str(data.get("timezone") or "").strip()

        cur_code = int(current.get("weather_code") or 0)
        cur_cond = _WMO_LABELS.get(cur_code, f"天气码{cur_code}")
        cur_temp = current.get("temperature_2m")
        cur_app = current.get("apparent_temperature")
        cur_hum = current.get("relative_humidity_2m")
        cur_wind = current.get("wind_speed_10m")

        header = f"实时天气 · {loc_label}" + (f"（{tz_name}）" if tz_name else "")
        cur_parts = [f"当前：{cur_cond}"]
        if cur_temp is not None:
            cur_parts.append(f"{float(cur_temp):.1f}°C")
        if cur_app is not None:
            cur_parts.append(f"体感 {float(cur_app):.1f}°C")
        if cur_hum is not None:
            cur_parts.append(f"湿度 {int(round(float(cur_hum)))}%")
        if cur_wind is not None:
            cur_parts.append(f"风速 {float(cur_wind):.1f} km/h")

        lines = [header, "，".join(cur_parts)]

        dates = daily.get("time") or []
        d_codes = daily.get("weather_code") or []
        d_max = daily.get("temperature_2m_max") or []
        d_min = daily.get("temperature_2m_min") or []
        d_prob = daily.get("precipitation_probability_max") or []
        d_sum = daily.get("precipitation_sum") or []

        if dates:
            lines.append("未来预报：")
            for i, d_str in enumerate(dates[:days]):
                wc = int(d_codes[i] or 0) if i < len(d_codes) else 0
                wlabel = _WMO_LABELS.get(wc, f"码{wc}")
                tmin = f"{float(d_min[i]):.1f}" if i < len(d_min) and d_min[i] is not None else "?"
                tmax = f"{float(d_max[i]):.1f}" if i < len(d_max) and d_max[i] is not None else "?"
                prob = int(round(float(d_prob[i] or 0))) if i < len(d_prob) and d_prob[i] is not None else 0
                psum = float(d_sum[i] or 0.0) if i < len(d_sum) and d_sum[i] is not None else 0.0
                rain_s = f"，降水概率 {prob}%" if prob > 0 else ""
                if psum > 0:
                    rain_s += f"（{psum:.1f}mm）"
                lines.append(f"- {d_str}：{wlabel}，{tmin}°C ~ {tmax}°C{rain_s}")

        alerts = _build_weather_alerts(current, daily)
        if alerts:
            lines.append("生活提醒：" + "；".join(alerts))

        return "\n".join(lines)
