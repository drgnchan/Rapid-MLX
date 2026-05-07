# SPDX-License-Identifier: Apache-2.0
"""OpenAI Responses API endpoint — /v1/responses."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from ..api.models import (
    ResponseOutputContent,
    ResponseOutputMessage,
    ResponsesRequest,
    ResponsesResponse,
    ResponsesUsage,
)
from ..config import get_config
from ..middleware.auth import check_rate_limit, verify_api_key
from ..service.helpers import (
    _disconnect_guard,
    _resolve_max_tokens,
    _resolve_model_name,
    _resolve_temperature,
    _resolve_top_p,
    _validate_model_name,
    _wait_with_disconnect,
    get_engine,
)

router = APIRouter()


def _dump_message(message) -> dict:
    """Return a plain dict for a Pydantic model or mapping-like message."""
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {k: v for k, v in dict(message).items() if v is not None}


def _normalize_content(content):
    """Convert Responses content part names to chat content part names."""
    if not isinstance(content, list):
        return content

    normalized = []
    for part in content:
        if hasattr(part, "model_dump"):
            item = part.model_dump(exclude_none=True)
        else:
            item = dict(part)
        if item.get("type") == "input_text":
            item = {**item, "type": "text"}
        normalized.append(item)
    return normalized


def _messages_from_input(request: ResponsesRequest) -> list[dict]:
    """Convert Responses API input into internal chat messages."""
    messages: list[dict] = []
    if request.instructions:
        messages.append({"role": "system", "content": request.instructions})

    if isinstance(request.input, str):
        messages.append({"role": "user", "content": request.input})
        return messages

    for raw_message in request.input:
        msg = _dump_message(raw_message)
        role = msg.get("role", "user")
        content = _normalize_content(msg.get("content"))
        messages.append({"role": role, "content": content})

    return messages


def _responses_usage(output) -> ResponsesUsage:
    input_tokens = output.prompt_tokens if hasattr(output, "prompt_tokens") else 0
    output_tokens = (
        output.completion_tokens if hasattr(output, "completion_tokens") else 0
    )
    return ResponsesUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


def _responses_payload(request: ResponsesRequest, output) -> ResponsesResponse:
    text = output.text if hasattr(output, "text") else ""
    finish_reason = getattr(output, "finish_reason", "stop")
    return ResponsesResponse(
        model=_resolve_model_name(request.model),
        output=[
            ResponseOutputMessage(
                content=[ResponseOutputContent(text=text)],
                finish_reason=finish_reason,
            )
        ],
        output_text=text,
        usage=_responses_usage(output),
    )


@router.post(
    "/v1/responses",
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
async def create_response(request: ResponsesRequest, raw_request: Request):
    """Create an OpenAI Responses API response via the chat generation path."""
    _validate_model_name(request.model)
    engine = get_engine(request.model)

    if request.max_output_tokens is not None and request.max_output_tokens < 1:
        raise HTTPException(
            status_code=400,
            detail="max_output_tokens must be at least 1",
        )
    if request.temperature is not None and (
        request.temperature < 0 or request.temperature > 2
    ):
        raise HTTPException(
            status_code=400,
            detail="temperature must be between 0 and 2",
        )

    messages = _messages_from_input(request)
    if not messages:
        raise HTTPException(status_code=400, detail="input must not be empty")

    if request.stream:
        return StreamingResponse(
            _disconnect_guard(stream_response(engine, messages, request), raw_request),
            media_type="text/event-stream",
        )

    timeout = request.timeout or get_config().default_timeout
    output = await _wait_with_disconnect(
        engine.chat(
            messages=messages,
            max_tokens=_resolve_max_tokens(request.max_output_tokens),
            temperature=_resolve_temperature(request.temperature),
            top_p=_resolve_top_p(request.top_p),
            stop=request.stop,
        ),
        raw_request,
        timeout=timeout,
    )
    if output is None:
        return Response(status_code=499)

    response = _responses_payload(request, output)
    return Response(
        content=response.model_dump_json(exclude_none=True),
        media_type="application/json",
    )


async def stream_response(
    engine,
    messages: list[dict],
    request: ResponsesRequest,
) -> AsyncIterator[str]:
    """Stream Responses API text deltas from the chat streaming path."""
    response_id = None
    async for output in engine.stream_chat(
        messages=messages,
        max_tokens=_resolve_max_tokens(request.max_output_tokens),
        temperature=_resolve_temperature(request.temperature),
        top_p=_resolve_top_p(request.top_p),
        stop=request.stop,
    ):
        if response_id is None:
            created_payload = _responses_payload(request, output)
            response_id = created_payload.id
            created_event = {
                "type": "response.created",
                "response": {
                    "id": response_id,
                    "object": "response",
                    "created_at": created_payload.created_at,
                    "status": "in_progress",
                    "model": _resolve_model_name(request.model),
                },
            }
            yield f"data: {json.dumps(created_event)}\n\n"

        delta = getattr(output, "new_text", None) or getattr(output, "text", "")
        if delta:
            delta_event = {"type": "response.output_text.delta", "delta": delta}
            yield f"data: {json.dumps(delta_event)}\n\n"
        if getattr(output, "finished", False):
            payload = _responses_payload(request, output).model_dump(exclude_none=True)
            payload["id"] = response_id
            completed_event = {"type": "response.completed", "response": payload}
            yield f"data: {json.dumps(completed_event)}\n\n"

    yield "data: [DONE]\n\n"
