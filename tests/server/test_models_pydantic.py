"""Tests for server Pydantic models."""

from __future__ import annotations

import pytest

pydantic = pytest.importorskip("pydantic")

from openjarvis.server.models import (  # noqa: E402
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ChoiceMessage,
    DeltaMessage,
    ModelListResponse,
    ModelObject,
    StreamChoice,
    UsageInfo,
)


class TestChatCompletionRequest:
    def test_minimal(self):
        req = ChatCompletionRequest(
            model="test-model",
            messages=[ChatMessage(role="user", content="Hello")],
        )
        assert req.model == "test-model"
        assert len(req.messages) == 1
        assert req.temperature == 0.7
        assert req.stream is False

    def test_with_options(self):
        req = ChatCompletionRequest(
            model="test",
            messages=[ChatMessage(role="user", content="Hi")],
            temperature=0.1,
            max_tokens=256,
            stream=True,
        )
        assert req.temperature == 0.1
        assert req.max_tokens == 256
        assert req.stream is True


class TestChatCompletionResponse:
    def test_defaults(self):
        resp = ChatCompletionResponse(
            model="test",
            choices=[Choice(message=ChoiceMessage(content="Hi"))],
        )
        assert resp.object == "chat.completion"
        assert resp.id.startswith("chatcmpl-")
        assert resp.created > 0
        assert len(resp.choices) == 1

    def test_usage(self):
        resp = ChatCompletionResponse(
            model="test",
            choices=[Choice(message=ChoiceMessage(content="Hi"))],
            usage=UsageInfo(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        )
        assert resp.usage.total_tokens == 8


class TestChatCompletionChunk:
    def test_defaults(self):
        chunk = ChatCompletionChunk(
            id="test-id",
            model="test",
            choices=[StreamChoice(delta=DeltaMessage(content="Hi"))],
        )
        assert chunk.object == "chat.completion.chunk"
        assert chunk.choices[0].delta.content == "Hi"


class TestModelListResponse:
    def test_empty(self):
        resp = ModelListResponse()
        assert resp.object == "list"
        assert resp.data == []

    def test_with_models(self):
        resp = ModelListResponse(
            data=[
                ModelObject(id="model-a"),
                ModelObject(id="model-b"),
            ]
        )
        assert len(resp.data) == 2
        assert resp.data[0].id == "model-a"
        assert resp.data[0].object == "model"


class TestChatMessage:
    def test_user_message(self):
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"

    def test_with_tool_call_id(self):
        msg = ChatMessage(role="tool", content="result", tool_call_id="abc")
        assert msg.tool_call_id == "abc"


class TestChatMessageContentParts:
    """``content`` may be a string or a list of OpenAI text parts."""

    def test_string_unchanged(self):
        assert ChatMessage(role="user", content="Hello").content == "Hello"

    def test_text_parts_joined(self):
        msg = ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Who are"},
                {"type": "text", "text": "you?"},
            ],
        )
        assert msg.content == "Who are\nyou?"

    def test_single_text_part(self):
        msg = ChatMessage(role="user", content=[{"type": "text", "text": "Hi"}])
        assert msg.content == "Hi"

    def test_empty_list(self):
        assert ChatMessage(role="user", content=[]).content == ""

    def test_none_becomes_empty_string(self):
        msg = ChatMessage(role="assistant", content=None, tool_calls=[])
        assert msg.content == ""

    def test_image_part_rejected(self):
        with pytest.raises(pydantic.ValidationError) as exc:
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "What is this?"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            )
        assert "unsupported content part type 'image_url'" in str(exc.value)

    def test_non_dict_part_rejected(self):
        with pytest.raises(pydantic.ValidationError) as exc:
            ChatMessage(role="user", content=["bare string"])
        assert "only 'text' parts are accepted" in str(exc.value)
