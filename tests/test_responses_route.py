# SPDX-License-Identifier: Apache-2.0
"""Tests for OpenAI Responses API compatibility."""

import sys
import types
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


class StubBaseEngine:
    pass


class StubBatchedEngine(StubBaseEngine):
    pass


@dataclass
class StubGenerationOutput:
    text: str
    tokens: list[int] | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    new_text: str | None = None
    finished: bool = True
    logprobs: list | None = None
    channel: str = "final"


def _install_engine_stub():
    """Avoid importing MLX-only engine modules in route-level tests."""
    engine_pkg = types.ModuleType("vllm_mlx.engine")
    engine_pkg.BaseEngine = StubBaseEngine
    engine_pkg.BatchedEngine = StubBatchedEngine
    engine_pkg.GenerationOutput = StubGenerationOutput
    engine_pkg.__path__ = []

    base_mod = types.ModuleType("vllm_mlx.engine.base")
    base_mod.BaseEngine = StubBaseEngine
    base_mod.GenerationOutput = StubGenerationOutput

    tool_parsers_mod = types.ModuleType("vllm_mlx.tool_parsers")
    tool_parsers_mod.ToolParserManager = MagicMock()

    sys.modules.setdefault("vllm_mlx.engine", engine_pkg)
    sys.modules.setdefault("vllm_mlx.engine.base", base_mod)
    sys.modules.setdefault("vllm_mlx.tool_parsers", tool_parsers_mod)


@pytest.fixture(autouse=True)
def clean_config():
    """Reset global server config before and after each test."""
    _install_engine_stub()
    from vllm_mlx.config import reset_config

    reset_config()
    yield
    reset_config()


@pytest.fixture
def mock_engine():
    engine = MagicMock()
    engine.is_mllm = False
    engine.preserve_native_tool_format = False
    engine.chat = AsyncMock(
        return_value=StubGenerationOutput(
            text="Hello!",
            tokens=[1, 2],
            prompt_tokens=3,
            completion_tokens=2,
            finish_reason="stop",
        )
    )
    return engine


def _make_app():
    from vllm_mlx.routes.responses import router

    app = FastAPI()
    app.include_router(router)
    return app


def test_responses_endpoint_accepts_string_input(mock_engine):
    from vllm_mlx.config import get_config

    cfg = get_config()
    cfg.engine = mock_engine
    cfg.model_name = "test-model"

    client = TestClient(_make_app())
    response = client.post(
        "/v1/responses",
        json={
            "model": "test-model",
            "instructions": "Be terse.",
            "input": "Say hello",
            "max_output_tokens": 32,
            "temperature": 0.2,
            "top_p": 0.9,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["id"].startswith("resp_")
    assert data["object"] == "response"
    assert data["status"] == "completed"
    assert data["model"] == "test-model"
    assert data["output_text"] == "Hello!"
    assert data["output"] == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello!"}],
            "finish_reason": "stop",
        }
    ]
    assert data["usage"] == {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
    }
    mock_engine.chat.assert_awaited_once_with(
        messages=[
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Say hello"},
        ],
        max_tokens=32,
        temperature=0.2,
        top_p=0.9,
        stop=None,
    )


def test_server_registers_responses_endpoint():
    from pathlib import Path

    server_source = (Path(__file__).parents[1] / "vllm_mlx" / "server.py").read_text()
    assert "routes.responses" in server_source
    assert "include_router(_responses_router)" in server_source
