"""OpenAI-compatible and DashScope multimodal Embedding client with strict validation."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
import math
from typing import Any
from urllib.parse import urlsplit

from msub.adapters.config import Endpoint
from msub.adapters.http_json import ModelAPIError, post_json

_DASHSCOPE_MM_ROUTE = "services/embeddings/multimodal-embedding/multimodal-embedding"
_MAX_BATCH = 10
_MAX_ITEMS = 2048
_MAX_TEXT_BYTES = 65536
_MAX_IMAGE_CHARS = 14 * 1024 * 1024  # ~10 MiB image in base64 data URI


def _is_dashscope_multimodal(endpoint: Endpoint) -> bool:
    base = endpoint.base_url.lower()
    model = endpoint.model.lower()
    return (
        "multimodal-embedding" in base
        or ("dashscope" in base and "/compatible-mode" not in base)
        or "vl-embedding" in model
        or "multimodal-embedding" in model
    )


def _normalize_dashscope_mm_endpoint(endpoint: Endpoint) -> tuple[Endpoint, str]:
    raw_base = endpoint.base_url.rstrip("/")
    lower_base = raw_base.lower()
    if lower_base.endswith("/services/embeddings/multimodal-embedding/multimodal-embedding"):
        new_base = raw_base[: -len("/multimodal-embedding")]
        route = "multimodal-embedding"
    elif lower_base.endswith("/services/embeddings/multimodal-embedding") or lower_base.endswith(
        "/multimodal-embedding"
    ):
        new_base = raw_base
        route = "multimodal-embedding"
    elif lower_base.endswith("/compatible-mode/v1"):
        new_base = raw_base[: -len("/compatible-mode/v1")] + "/api/v1"
        route = _DASHSCOPE_MM_ROUTE
    elif lower_base.endswith("/compatible-mode"):
        new_base = raw_base[: -len("/compatible-mode")] + "/api/v1"
        route = _DASHSCOPE_MM_ROUTE
    else:
        parsed = urlsplit(raw_base)
        if parsed.path == "" and "dashscope" in (parsed.hostname or "").lower():
            new_base = raw_base + "/api/v1"
        else:
            new_base = raw_base
        route = _DASHSCOPE_MM_ROUTE

    if new_base != endpoint.base_url:
        endpoint = Endpoint(
            base_url=new_base,
            model=endpoint.model,
            api_key=endpoint.api_key,
            timeout=endpoint.timeout,
        )
    return endpoint, route


def _validate_image_ref(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("Image reference must be a string")
    ref = raw.strip()
    if not ref or len(ref) > _MAX_IMAGE_CHARS:
        raise ValueError("Image reference must be non-empty and within size limit")
    if ref.startswith("data:image/") and ";base64," in ref[:64]:
        return ref
    if ref.startswith("https://") or ref.startswith("http://"):
        return ref
    raise ValueError("Image reference must be a data:image/...;base64,... URI or HTTP(S) URL")


class EmbeddingClient:
    """Calls OpenAI /embeddings or DashScope multimodal-embedding in batches of 10."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        dimensions: int = 1024,
        request_fn: Callable[[Endpoint, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        if type(dimensions) is not int or not 1 <= dimensions <= 4096:
            raise ValueError("Embedding dimensions must be in 1..4096")
        self.endpoint = endpoint
        self.dimensions = dimensions
        self._is_dashscope_mm = _is_dashscope_multimodal(endpoint)
        if self._is_dashscope_mm:
            self.endpoint, self._route = _normalize_dashscope_mm_endpoint(endpoint)
        else:
            self.endpoint = endpoint
            self._route = "embeddings"
        self._request_fn = request_fn if request_fn is not None else post_json

    @property
    def supports_images(self) -> bool:
        """Whether this endpoint accepts multimodal image inputs."""
        return self._is_dashscope_mm

    def _parse_rows(self, rows_raw: Any, expected_count: int) -> list[list[float]]:
        if not isinstance(rows_raw, list) or len(rows_raw) != expected_count:
            raise ValueError("row count mismatch")
        if any(not isinstance(row, dict) or type(row.get("index")) is not int for row in rows_raw):
            raise ValueError("invalid row")
        rows = sorted(rows_raw, key=lambda item: item["index"])
        if [row["index"] for row in rows] != list(range(expected_count)):
            raise ValueError("index mismatch")
        vectors: list[list[float]] = []
        for row in rows:
            vector = row["embedding"]
            if (
                not isinstance(vector, list)
                or len(vector) != self.dimensions
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)
                or not 0 < math.hypot(*vector) < math.inf
            ):
                raise ValueError("invalid vector")
            vectors.append([float(v) for v in vector])
        return vectors

    async def _embed_dashscope_batch(self, batch: list[dict[str, str]]) -> list[list[float]]:
        data = await self._request_fn(
            self.endpoint,
            self._route,
            {
                "model": self.endpoint.model,
                "input": {"contents": batch},
                "parameters": {
                    "dimension": self.dimensions,
                    "enable_fusion": False,
                },
            },
        )
        try:
            out_obj = data["output"]
            if not isinstance(out_obj, dict):
                raise ValueError("invalid output object")
            return self._parse_rows(out_obj["embeddings"], len(batch))
        except (ValueError, KeyError, TypeError, OverflowError):
            raise ModelAPIError("Invalid embedding response") from None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if (
            not isinstance(texts, list)
            or not 1 <= len(texts) <= _MAX_ITEMS
            or any(
                not isinstance(s, str) or not s.strip() or len(s.encode("utf-8")) > _MAX_TEXT_BYTES
                for s in texts
            )
        ):
            raise ValueError("Nonempty text batch required")

        if self._is_dashscope_mm:
            return await self.embed_multimodal([{"text": s} for s in texts])

        output: list[list[float]] = []
        for start in range(0, len(texts), _MAX_BATCH):
            batch = texts[start : start + _MAX_BATCH]
            data = await self._request_fn(
                self.endpoint,
                "embeddings",
                {
                    "model": self.endpoint.model,
                    "input": batch,
                    "dimensions": self.dimensions,
                    "encoding_format": "float",
                },
            )
            try:
                output.extend(self._parse_rows(data["data"], len(batch)))
            except (ValueError, KeyError, TypeError, OverflowError):
                raise ModelAPIError("Invalid embedding response") from None
        return output

    async def embed_images(self, images: list[str]) -> list[list[float]]:
        """Embed image data URIs or HTTP(S) URLs into the shared vector space."""
        if not self._is_dashscope_mm:
            raise ValueError("Current embedding endpoint does not support image inputs")
        if not isinstance(images, list) or not 1 <= len(images) <= _MAX_ITEMS:
            raise ValueError("Nonempty image batch required")
        items = [{"image": _validate_image_ref(img)} for img in images]
        return await self.embed_multimodal(items)

    async def embed_multimodal(self, items: list[dict[str, str]]) -> list[list[float]]:
        """Embed mixed {'text': ...} and {'image': ...} items independently in one shared space."""
        if not isinstance(items, list) or not 1 <= len(items) <= _MAX_ITEMS:
            raise ValueError("Nonempty multimodal batch required")

        normalized: list[dict[str, str]] = []
        for item in items:
            if not isinstance(item, Mapping) or len(item) != 1:
                raise ValueError("Each multimodal item must have exactly one key ('text' or 'image')")
            if "text" in item:
                txt = item["text"]
                if not isinstance(txt, str) or not txt.strip() or len(txt.encode("utf-8")) > _MAX_TEXT_BYTES:
                    raise ValueError("Nonempty text item required")
                normalized.append({"text": txt})
            elif "image" in item:
                if not self._is_dashscope_mm:
                    raise ValueError("OpenAI /embeddings mode supports text inputs only")
                normalized.append({"image": _validate_image_ref(item["image"])})
            else:
                raise ValueError("Unsupported multimodal item key; expected 'text' or 'image'")

        if not self._is_dashscope_mm:
            return await self.embed([row["text"] for row in normalized])

        output: list[list[float]] = []
        for start in range(0, len(normalized), _MAX_BATCH):
            batch = normalized[start : start + _MAX_BATCH]
            output.extend(await self._embed_dashscope_batch(batch))
        return output
