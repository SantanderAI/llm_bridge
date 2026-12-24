# Copyright (c) 2026 Santander Group
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the vendor SDK adapters.

The real vendor SDKs (``openai``, ``boto3``, ``google-genai``) are never
installed in CI's base job. These tests inject lightweight fakes into
``sys.modules`` so the adapter request/response mapping is exercised without
network access or credentials.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from llm_bridge import create_llm

MESSAGES = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hello"},
]


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_openai(monkeypatch):
    captured: dict[str, Any] = {}

    class _Msg:
        content = "openai-reply"

    class _Choice:
        message = _Msg()
        finish_reason = "stop"

    class _Usage:
        prompt_tokens = 11
        completion_tokens = 7

    class _Resp:
        model = "gpt-test"
        choices = [_Choice()]
        usage = _Usage()

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _Resp()

    class _Chat:
        completions = _Completions()

    class OpenAI:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.chat = _Chat()

    mod = types.ModuleType("openai")
    mod.OpenAI = OpenAI
    monkeypatch.setitem(sys.modules, "openai", mod)
    return captured


def test_openai_chat_maps_response(fake_openai):
    llm = create_llm({"provider": "openai", "model": "gpt-test", "api_key": "x"})
    assert llm.provider == "openai"
    resp = llm.chat(MESSAGES, temperature=0.1, max_tokens=64)
    assert resp.content == "openai-reply"
    assert resp.model == "gpt-test"
    assert resp.prompt_tokens == 11
    assert resp.completion_tokens == 7
    assert resp.total_tokens == 18
    assert fake_openai["model"] == "gpt-test"
    assert fake_openai["messages"] == MESSAGES


# --------------------------------------------------------------------------- #
# DeepSeek
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_deepseek_openai(monkeypatch):
    captured: dict[str, Any] = {}

    class _Msg:
        content = "deepseek-reply"

    class _Choice:
        message = _Msg()
        finish_reason = "stop"

    class _Usage:
        prompt_tokens = 13
        completion_tokens = 8

    class _Resp:
        model = "deepseek-v4-pro"
        choices = [_Choice()]
        usage = _Usage()

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _Resp()

    class _Chat:
        completions = _Completions()

    class OpenAI:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.chat = _Chat()

    mod = types.ModuleType("openai")
    mod.OpenAI = OpenAI
    monkeypatch.setitem(sys.modules, "openai", mod)
    return captured


def test_deepseek_chat_maps_response(fake_deepseek_openai):
    llm = create_llm(
        {"provider": "deepseek", "model": "deepseek-v4-pro", "api_key": "deepseek-key"}
    )
    assert llm.provider == "deepseek"
    resp = llm.chat(MESSAGES, temperature=0.1, max_tokens=64, reasoning_effort="high")
    assert resp.content == "deepseek-reply"
    assert resp.model == "deepseek-v4-pro"
    assert resp.prompt_tokens == 13
    assert resp.completion_tokens == 8
    assert resp.total_tokens == 21
    assert fake_deepseek_openai["init"]["api_key"] == "deepseek-key"
    assert fake_deepseek_openai["init"]["base_url"] == "https://api.deepseek.com"
    assert fake_deepseek_openai["model"] == "deepseek-v4-pro"
    assert fake_deepseek_openai["messages"] == MESSAGES
    assert fake_deepseek_openai["reasoning_effort"] == "high"


def test_deepseek_base_url_override(fake_deepseek_openai):
    create_llm(
        {
            "provider": "deepseek",
            "model": "deepseek-v4-flash",
            "api_key": "x",
            "base_url": "https://example.test/deepseek",
        }
    )
    assert fake_deepseek_openai["init"]["base_url"] == "https://example.test/deepseek"


# --------------------------------------------------------------------------- #
# Alibaba Qwen
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_qwen_openai(monkeypatch):
    captured: dict[str, Any] = {}

    class _Msg:
        content = "qwen-reply"

    class _Choice:
        message = _Msg()
        finish_reason = "stop"

    class _Usage:
        prompt_tokens = 9
        completion_tokens = 4

    class _Resp:
        model = "qwen-plus"
        choices = [_Choice()]
        usage = _Usage()

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _Resp()

    class _Chat:
        completions = _Completions()

    class OpenAI:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.chat = _Chat()

    mod = types.ModuleType("openai")
    mod.OpenAI = OpenAI
    monkeypatch.setitem(sys.modules, "openai", mod)
    return captured


def test_qwen_chat_maps_response(fake_qwen_openai):
    llm = create_llm({"provider": "qwen", "model": "qwen-plus", "api_key": "dashscope-key"})
    assert llm.provider == "qwen"
    resp = llm.chat(MESSAGES, temperature=0.1, max_tokens=64, top_p=0.8)
    assert resp.content == "qwen-reply"
    assert resp.model == "qwen-plus"
    assert resp.prompt_tokens == 9
    assert resp.completion_tokens == 4
    assert resp.total_tokens == 13
    assert fake_qwen_openai["init"]["api_key"] == "dashscope-key"
    assert (
        fake_qwen_openai["init"]["base_url"]
        == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )
    assert fake_qwen_openai["model"] == "qwen-plus"
    assert fake_qwen_openai["messages"] == MESSAGES
    assert fake_qwen_openai["top_p"] == 0.8


def test_qwen_base_url_override(fake_qwen_openai):
    create_llm(
        {
            "provider": "qwen",
            "model": "qwen-plus",
            "api_key": "x",
            "base_url": "https://example.test/qwen",
        }
    )
    assert fake_qwen_openai["init"]["base_url"] == "https://example.test/qwen"


# --------------------------------------------------------------------------- #
# AWS Bedrock
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_boto3(monkeypatch):
    captured: dict[str, Any] = {}

    class _Client:
        def converse(self, **kwargs):
            captured.update(kwargs)
            return {
                "output": {"message": {"content": [{"text": "bedrock-reply"}]}},
                "usage": {"inputTokens": 5, "outputTokens": 3},
                "stopReason": "end_turn",
            }

    class _Session:
        def __init__(self, **kwargs):
            captured["session"] = kwargs

        def client(self, name, **kwargs):
            captured["client"] = name
            return _Client()

    mod = types.ModuleType("boto3")
    mod.Session = _Session
    monkeypatch.setitem(sys.modules, "boto3", mod)
    return captured


def test_bedrock_chat_maps_response(fake_boto3):
    llm = create_llm({"provider": "bedrock", "model": "anthropic.claude", "region": "eu-west-1"})
    assert llm.provider == "bedrock"
    resp = llm.chat(MESSAGES, temperature=0.2, max_tokens=128, top_p=0.9)
    assert resp.content == "bedrock-reply"
    assert resp.prompt_tokens == 5
    assert resp.completion_tokens == 3
    assert resp.finish_reason == "end_turn"
    assert fake_boto3["client"] == "bedrock-runtime"
    # system message is split out from the turns
    assert fake_boto3["system"] == [{"text": "be brief"}]
    assert fake_boto3["inferenceConfig"]["topP"] == 0.9


def test_bedrock_alias_aws(fake_boto3):
    llm = create_llm({"provider": "aws", "model": "meta.llama"})
    assert llm.chat(MESSAGES).content == "bedrock-reply"


@pytest.mark.parametrize("method", ["chat", "complete"])
@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        pytest.param([{"text": "hello"}], "hello", id="single-text"),
        pytest.param(
            [{"text": "Hello"}, {"text": " world"}, {"text": "!\n"}],
            "Hello world!\n",
            id="multiple-text-preserves-whitespace",
        ),
        pytest.param(
            [{"reasoningContent": {"redactedContent": b"opaque"}}, {"text": "answer"}],
            "answer",
            id="non-text-first",
        ),
        pytest.param(
            [
                {"text": "first"},
                {"reasoningContent": {"redactedContent": b"opaque"}},
                {"text": "second"},
            ],
            "firstsecond",
            id="interleaved-non-text",
        ),
        pytest.param([{"text": ""}, {"text": "answer"}], "answer", id="empty-text-first"),
        pytest.param(
            [{"toolUse": {"toolUseId": "test", "name": "lookup", "input": {}}}],
            "",
            id="non-text-only",
        ),
        pytest.param([], "", id="empty-content"),
    ],
)
def test_bedrock_preserves_text_blocks(fake_boto3, monkeypatch, method, blocks, expected):
    from copy import deepcopy

    llm = create_llm({"provider": "bedrock", "model": "test-model"})
    raw = {
        "output": {"message": {"content": blocks}},
        "usage": {"inputTokens": 5, "outputTokens": 3},
        "stopReason": "end_turn",
    }
    original = deepcopy(raw)
    monkeypatch.setattr(llm._client, "converse", lambda **kwargs: raw)

    response = llm.chat(MESSAGES) if method == "chat" else llm.complete("hello")

    assert response.content == expected
    assert response.raw is raw
    assert raw == original
    assert response.model == "test-model"
    assert response.prompt_tokens == 5
    assert response.completion_tokens == 3
    assert response.finish_reason == "end_turn"


# --------------------------------------------------------------------------- #
# Google Gemini
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_google(monkeypatch):
    captured: dict[str, Any] = {}

    class _Part:
        @staticmethod
        def from_text(text):
            return {"text": text}

    class _Content:
        def __init__(self, role, parts):
            self.role = role
            self.parts = parts

    class _GenerateContentConfig:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

    class _Usage:
        prompt_token_count = 4
        candidates_token_count = 6

    class _Resp:
        text = "gemini-reply"
        usage_metadata = _Usage()

    class _Models:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return _Resp()

    class _Client:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.models = _Models()

    genai = types.ModuleType("google.genai")
    genai.Client = _Client
    types_mod = types.ModuleType("google.genai.types")
    types_mod.Part = _Part
    types_mod.Content = _Content
    types_mod.GenerateContentConfig = _GenerateContentConfig
    genai.types = types_mod

    google_pkg = types.ModuleType("google")
    google_pkg.genai = genai

    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)
    return captured


def test_google_chat_maps_response(fake_google):
    llm = create_llm({"provider": "google", "model": "gemini-2.5-flash", "api_key": "x"})
    assert llm.provider == "google"
    resp = llm.chat(MESSAGES, temperature=0.3, max_tokens=256)
    assert resp.content == "gemini-reply"
    assert resp.prompt_tokens == 4
    assert resp.completion_tokens == 6
    assert captured_model(fake_google) == "gemini-2.5-flash"


def test_google_alias_gemini(fake_google):
    llm = create_llm({"provider": "gemini", "model": "gemini-2.5-flash"})
    assert llm.chat(MESSAGES).content == "gemini-reply"


def captured_model(captured: dict) -> str:
    return captured["model"]
