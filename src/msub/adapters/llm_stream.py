"""OpenAI-compatible SSE streaming backend implementing ReasoningBackend."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
import json
import threading
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from msub.adapters.config import Endpoint
from msub.adapters.http_json import ModelAPIError, _NoRedirect
from msub.subsystems.reasoning.context_pruner import GenerationRequest


def parse_sse_line(raw_line: str) -> tuple[str | None, bool]:
    """Parse a single SSE line into ``(delta_text, is_done)``."""
    line = raw_line.strip()
    if not line or line.startswith(":") or not line.startswith("data:"):
        return None, False
    payload = line[5:].strip()
    if not payload:
        return None, False
    if payload == "[DONE]":
        return None, True
    try:
        obj = json.loads(payload)
    except ValueError:
        return None, False
    if not isinstance(obj, dict):
        return None, False
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, False
    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
    if not isinstance(delta, dict):
        return None, False
    content = delta.get("content")
    if isinstance(content, str) and content:
        return content, False
    return None, False


def parse_sse_lines(lines: Iterable[str]) -> list[str]:
    """Pure helper parsing an iterable of SSE lines until ``[DONE]``."""
    chunks: list[str] = []
    for raw in lines:
        text, done = parse_sse_line(raw)
        if text is not None:
            chunks.append(text)
        if done:
            break
    return chunks


class OpenAIStreamBackend:
    """Streaming chat/completions adapter driven on a background reader thread."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        vlm_endpoint: Endpoint | None = None,
        temperature: float = 0.7,
        max_tokens: int = 400,
    ) -> None:
        self.endpoint = endpoint
        self.vlm_endpoint = vlm_endpoint
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

    def _select_endpoint(self, request: GenerationRequest) -> Endpoint:
        if request.images and self.vlm_endpoint is not None:
            return self.vlm_endpoint
        return self.endpoint

    def _build_body(self, request: GenerationRequest, endpoint: Endpoint | None = None) -> dict[str, Any]:
        target_ep = endpoint if endpoint is not None else self._select_endpoint(request)
        messages: list[dict[str, Any]] = [dict(m) for m in request.messages]
        if request.images:
            # Attach images onto the final user message using OpenAI multimodal content blocks.
            last_user_idx = -1
            for i in range(len(messages) - 1, -1, -1):
                if messages[i].get("role") == "user":
                    last_user_idx = i
                    break
            if last_user_idx >= 0:
                orig_text = str(messages[last_user_idx].get("content") or "")
                blocks: list[dict[str, Any]] = [{"type": "text", "text": orig_text}]
                for img in request.images:
                    label = str(img.get("label") or "").strip()
                    if label:
                        blocks.append({"type": "text", "text": f"[附图像：{label}]"})
                    data_uri = str(img.get("data_uri") or "").strip()
                    if data_uri:
                        blocks.append({"type": "image_url", "image_url": {"url": data_uri}})
                messages[last_user_idx] = {"role": "user", "content": blocks}

        body: dict[str, Any] = {
            "model": target_ep.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
        }
        if (urlsplit(target_ep.base_url).hostname or "").lower() == "api.deepseek.com":
            body["thinking"] = {"type": "disabled"}
        return body

    async def stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        target_ep = self._select_endpoint(request)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[object] = asyncio.Queue()
        stop_flag = threading.Event()
        resp_holder: list[Any] = []
        sentinel = object()
        body_bytes = json.dumps(
            self._build_body(request, target_ep),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

        def _put(item: object) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass

        def _reader() -> None:
            resp = None
            try:
                req = Request(
                    target_ep.base_url.rstrip("/") + "/chat/completions",
                    data=body_bytes,
                    headers={
                        "Authorization": "Bearer " + target_ep.api_key,
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                    },
                    method="POST",
                )
                resp = build_opener(_NoRedirect()).open(req, timeout=target_ep.timeout)
                resp_holder.append(resp)
                while not stop_flag.is_set():
                    raw = resp.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace")
                    delta, done = parse_sse_line(line)
                    if delta is not None:
                        _put(delta)
                    if done:
                        break
            except HTTPError as exc:
                exc.close()
                if not stop_flag.is_set():
                    _put(ModelAPIError(f"API HTTP {exc.code}"))
            except (URLError, TimeoutError, OSError):
                if not stop_flag.is_set():
                    _put(ModelAPIError("API streaming transport failed or timed out"))
            except Exception:
                if not stop_flag.is_set():
                    _put(ModelAPIError("API streaming request failed"))
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                _put(sentinel)

        worker = threading.Thread(target=_reader, name="msub-llm-sse", daemon=True)
        worker.start()

        try:
            while True:
                item = await queue.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield str(item)
        finally:
            stop_flag.set()
            if resp_holder:
                try:
                    resp_holder[0].close()
                except Exception:
                    pass
