"""Plain-text chat clients for local Ollama or OpenAI-compatible endpoints.

Standard library only. Supports OpenAI-compatible `/v1/chat/completions`
(NRP, OpenAI, DeepSeek, vLLM, ...) and Ollama's native `/api/chat`.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

RETRY_STATUSES = {429, 500, 502, 503, 504}
DEFAULT_ATTEMPTS = 8
MAX_RETRY_DELAY = 30


class LLMError(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    assistant_message: dict[str, Any]
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    attempts: int = DEFAULT_ATTEMPTS,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_error = ""
    for attempt in range(attempts):
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", **headers},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:600]
            if exc.code not in RETRY_STATUSES:
                raise LLMError(f"HTTP {exc.code} from {url}: {detail}") from None
            last_error = f"HTTP {exc.code}: {detail}"
        except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < attempts - 1:
            delay = min(MAX_RETRY_DELAY, 2 ** (attempt + 1))
            print(f"  [retry] attempt {attempt + 1} failed ({last_error}); waiting {delay}s")
            time.sleep(delay)
    raise LLMError(f"Giving up on {url} after {attempts} attempts: {last_error}")


class ChatClient:
    provider = "base"

    def __init__(
        self,
        url: str,
        model: str,
        temperature: float | None = None,
        timeout: float = 300.0,
        attempts: int = DEFAULT_ATTEMPTS,
    ):
        self.url = url
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.attempts = max(1, attempts)

    def chat(self, messages: list[dict[str, Any]]) -> Reply:
        raise NotImplementedError


class OpenAICompatibleClient(ChatClient):
    """OpenAI-compatible `/v1/chat/completions` (NRP, OpenAI, DeepSeek, vLLM...)."""

    provider = "openai"

    def __init__(self, url: str, model: str, api_key: str | None = None, **kw: Any):
        super().__init__(url, model, **kw)
        self.api_key = api_key

    def chat(self, messages: list[dict[str, Any]]) -> Reply:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post_json(self.url, payload, headers, self.timeout, self.attempts)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"Unexpected response: {json.dumps(data)[:600]}") from None
        text = message.get("content") or ""
        # Never send reasoning_content back in history (some hosts reject it).
        assistant = {"role": "assistant", "content": text}
        usage = data.get("usage") or {}
        return Reply(
            text=text,
            assistant_message=assistant,
            usage={
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
            },
            raw=data,
        )


class OllamaClient(ChatClient):
    """Ollama native `/api/chat`."""

    provider = "ollama"

    def __init__(
        self,
        url: str,
        model: str,
        num_ctx: int | None = 16384,
        think: bool | None = None,
        **kw: Any,
    ):
        super().__init__(url, model, **kw)
        self.num_ctx = num_ctx
        self.think = think

    def chat(self, messages: list[dict[str, Any]]) -> Reply:
        options: dict[str, Any] = {}
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        if self.temperature is not None:
            options["temperature"] = self.temperature
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if options:
            payload["options"] = options
        if self.think is not None:
            payload["think"] = self.think
        data = _post_json(self.url, payload, {}, self.timeout, self.attempts)
        message = data.get("message") or {}
        text = message.get("content") or ""
        assistant = {"role": "assistant", "content": text}
        return Reply(
            text=text,
            assistant_message=assistant,
            usage={
                "prompt_tokens": data.get("prompt_eval_count", 0),
                "completion_tokens": data.get("eval_count", 0),
            },
            raw=data,
        )


DEFAULT_URLS = {
    "ollama": "http://localhost:11434/api/chat",
    "nrp": "https://ellm.nrp-nautilus.io/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
}


def make_client(
    provider: str,
    model: str,
    url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    num_ctx: int | None = 16384,
    think: bool | None = None,
    timeout: float = 300.0,
    attempts: int = DEFAULT_ATTEMPTS,
) -> ChatClient:
    provider = provider.lower()
    if provider == "ollama":
        return OllamaClient(
            url or DEFAULT_URLS["ollama"],
            model,
            num_ctx=num_ctx,
            think=think,
            temperature=temperature,
            timeout=timeout,
            attempts=attempts,
        )
    if provider in {"nrp", "openai", "deepseek"}:
        return OpenAICompatibleClient(
            url or DEFAULT_URLS.get(provider, DEFAULT_URLS["nrp"]),
            model,
            api_key=api_key,
            temperature=temperature,
            timeout=timeout,
            attempts=attempts,
        )
    raise ValueError(f"Unknown provider {provider!r}: use ollama, nrp, deepseek, or openai")
