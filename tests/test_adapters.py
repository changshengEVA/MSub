"""Unit tests for adapters (config, SSE parser, embedding validation) using fakes only."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from msub.adapters import (
    EmbeddingClient,
    Endpoint,
    LabConfig,
    ModelAPIError,
    parse_sse_lines,
    read_env,
)


def test_read_env_and_lab_config_optional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for prefix in ("MSUB_", "M_AGENT_"):
        for suffix in (
            "LLM_BASE_URL",
            "LLM_MODEL",
            "LLM_API_KEY",
            "LLM_TIMEOUT",
            "VLM_BASE_URL",
            "VLM_MODEL",
            "VLM_API_KEY",
            "VLM_TIMEOUT",
            "EMBED_BASE_URL",
            "EMBED_MODEL",
            "EMBED_API_KEY",
            "EMBED_DIMENSIONS",
            "EMBED_TIMEOUT",
        ):
            monkeypatch.delenv(prefix + suffix, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "MSUB_LLM_BASE_URL='https://api.example.com/v1'\n"
        "MSUB_LLM_MODEL=demo-model\n"
        "MSUB_LLM_API_KEY=sk-test-123\n"
        "export MSUB_EMBED_DIMENSIONS=256\n",
        encoding="utf-8",
    )
    vals = read_env(env_file)
    assert vals["MSUB_LLM_BASE_URL"] == "https://api.example.com/v1"
    assert vals["MSUB_EMBED_DIMENSIONS"] == "256"

    cfg = LabConfig.load(env_file)
    assert cfg.llm is not None
    assert cfg.vlm is None
    assert cfg.embedding is None  # incomplete → None, never raises
    assert cfg.embedding_dimensions == 256
    pub = str(cfg.public())
    assert "sk-test-123" not in pub


def test_legacy_m_agent_env_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for prefix in ("MSUB_", "M_AGENT_"):
        for suffix in (
            "LLM_BASE_URL",
            "LLM_MODEL",
            "LLM_API_KEY",
            "LLM_TIMEOUT",
            "EMBED_DIMENSIONS",
            "QQ_PRIMARY_USER",
        ):
            monkeypatch.delenv(prefix + suffix, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "M_AGENT_LLM_BASE_URL=https://api.example.com/v1\n"
        "M_AGENT_LLM_MODEL=legacy-model\n"
        "M_AGENT_LLM_API_KEY=sk-legacy\n"
        "M_AGENT_EMBED_DIMENSIONS=512\n"
        "M_AGENT_QQ_PRIMARY_USER=10086\n",
        encoding="utf-8",
    )
    cfg = LabConfig.load(env_file)
    assert cfg.llm is not None and cfg.llm.model == "legacy-model"
    assert cfg.embedding_dimensions == 512
    assert cfg.qq.primary_user == "10086"
    # MSUB_* takes precedence over M_AGENT_* in os.environ.
    monkeypatch.setenv("M_AGENT_LLM_MODEL", "legacy-env")
    monkeypatch.setenv("MSUB_LLM_MODEL", "msub-env")
    cfg2 = LabConfig.load(env_file)
    assert cfg2.llm is not None and cfg2.llm.model == "msub-env"


def test_vlm_endpoint_side_by_side_with_text_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for prefix in ("MSUB_", "M_AGENT_"):
        for suffix in (
            "LLM_BASE_URL",
            "LLM_MODEL",
            "LLM_API_KEY",
            "LLM_TIMEOUT",
            "VLM_BASE_URL",
            "VLM_MODEL",
            "VLM_API_KEY",
            "VLM_TIMEOUT",
        ):
            monkeypatch.delenv(prefix + suffix, raising=False)

    # 1) Empty MSUB_VLM_* placeholders alongside populated M_AGENT_LLM_* -> llm loaded, vlm None.
    env_blank = tmp_path / "blank.env"
    env_blank.write_text(
        "M_AGENT_LLM_BASE_URL=https://api.deepseek.com/v1\n"
        "M_AGENT_LLM_MODEL=deepseek-chat\n"
        "M_AGENT_LLM_API_KEY=sk-deepseek-test\n"
        "MSUB_VLM_BASE_URL=\n"
        "MSUB_VLM_MODEL=\n"
        "MSUB_VLM_API_KEY=\n"
        "MSUB_VLM_TIMEOUT=90\n",
        encoding="utf-8",
    )
    cfg_blank = LabConfig.load(env_blank)
    assert cfg_blank.llm is not None and cfg_blank.llm.model == "deepseek-chat"
    assert cfg_blank.vlm is None
    assert cfg_blank.public()["vlm"] is None

    # 2) Populated MSUB_VLM_* coexists with M_AGENT_LLM_* and never leaks API key in public().
    env_full = tmp_path / "full.env"
    env_full.write_text(
        "M_AGENT_LLM_BASE_URL=https://api.deepseek.com/v1\n"
        "M_AGENT_LLM_MODEL=deepseek-chat\n"
        "M_AGENT_LLM_API_KEY=sk-deepseek-test\n"
        "MSUB_VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1\n"
        "MSUB_VLM_MODEL=qwen-vl-max\n"
        "MSUB_VLM_API_KEY=sk-vlm-secret-xyz\n"
        "MSUB_VLM_TIMEOUT=45\n",
        encoding="utf-8",
    )
    cfg_full = LabConfig.load(env_full)
    assert cfg_full.llm is not None and cfg_full.llm.model == "deepseek-chat"
    assert cfg_full.vlm is not None
    assert cfg_full.vlm.model == "qwen-vl-max"
    assert cfg_full.vlm.timeout == 45.0
    pub = cfg_full.public()
    assert pub["vlm"] == {
        "model": "qwen-vl-max",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    }
    assert "sk-vlm-secret-xyz" not in str(pub)

    # 3) Legacy M_AGENT_VLM_* works, and MSUB_VLM_* takes precedence over M_AGENT_VLM_*.
    env_legacy = tmp_path / "legacy.env"
    env_legacy.write_text(
        "M_AGENT_VLM_BASE_URL=https://api.example.com/v1\n"
        "M_AGENT_VLM_MODEL=legacy-vlm\n"
        "M_AGENT_VLM_API_KEY=sk-legacy-vlm\n",
        encoding="utf-8",
    )
    cfg_legacy = LabConfig.load(env_legacy)
    assert cfg_legacy.vlm is not None and cfg_legacy.vlm.model == "legacy-vlm"

    monkeypatch.setenv("M_AGENT_VLM_MODEL", "legacy-env-vlm")
    monkeypatch.setenv("MSUB_VLM_MODEL", "msub-env-vlm")
    cfg_override = LabConfig.load(env_legacy)
    assert cfg_override.vlm is not None and cfg_override.vlm.model == "msub-env-vlm"


def test_endpoint_validation() -> None:
    # HTTPS allowed
    e1 = Endpoint("https://api.example.com/v1", "m", "key", 30)
    assert e1.model == "m"
    # HTTP localhost allowed
    e2 = Endpoint("http://127.0.0.1:8080/v1", "m", "key", 30)
    assert e2.base_url.startswith("http://127.0.0.1")
    e3 = Endpoint("http://localhost:11434/v1", "m", "key", 30)
    assert e3.base_url.startswith("http://localhost")
    # HTTP remote rejected
    with pytest.raises(ValueError):
        Endpoint("http://api.example.com/v1", "m", "key", 30)
    # Query / creds rejected
    with pytest.raises(ValueError):
        Endpoint("https://user:pass@api.example.com/v1", "m", "key", 30)
    with pytest.raises(ValueError):
        Endpoint("https://api.example.com/v1?x=1", "m", "key", 30)


def test_parse_sse_lines() -> None:
    lines = [
        ": keep-alive\n",
        "\n",
        'data: {"choices":[{"delta":{"content":"<thought>"}}]}\n',
        'data: {"choices":[{"delta":{"content":"你好"}}]}\n',
        'data: {"choices":[{"delta":{}}]}\n',
        'data: {"choices":[{"delta":{"content":"</thought>"}}]}\n',
        "data: [DONE]\n",
        'data: {"choices":[{"delta":{"content":"ignored"}}]}\n',
    ]
    assert parse_sse_lines(lines) == ["<thought>", "你好", "</thought>"]


def test_embedding_client_validation() -> None:
    ep = Endpoint("https://api.example.com/v1", "emb", "key", 10)

    async def fake_ok(endpoint, route, payload):
        assert route == "embeddings"
        n = len(payload["input"])
        return {
            "data": [
                {"index": n - 1 - i, "embedding": [1.0, 0.0, 0.0, 0.0]}
                for i in range(n)
            ]
        }

    client = EmbeddingClient(ep, dimensions=4, request_fn=fake_ok)
    vecs = asyncio.run(client.embed([f"t{i}" for i in range(12)]))
    assert len(vecs) == 12
    assert all(len(v) == 4 for v in vecs)

    async def fake_bad_dim(endpoint, route, payload):
        return {"data": [{"index": 0, "embedding": [1.0, 2.0]}]}

    bad = EmbeddingClient(ep, dimensions=4, request_fn=fake_bad_dim)
    with pytest.raises(ModelAPIError):
        asyncio.run(bad.embed(["oops"]))

    async def fake_zero(endpoint, route, payload):
        return {"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0, 0.0]}]}

    bad2 = EmbeddingClient(ep, dimensions=4, request_fn=fake_zero)
    with pytest.raises(ModelAPIError):
        asyncio.run(bad2.embed(["zero"]))
