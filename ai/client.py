"""Local Ollama chat client and replaceable client interface."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import time
from typing import Any, Protocol
import urllib.error
import urllib.request

DEFAULT_MODEL = "qwen3:1.7b"
DEFAULT_NUM_CTX = 4096
DEFAULT_NUM_PREDICT = 150
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class ChatResponse:
    """Normalized reply from a chat model client."""

    content: str
    thinking: str = ""
    done_reason: str = "stop"
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    elapsed_seconds: float = 0.0
    error: str = ""


class ChatClient(Protocol):
    """Replaceable model client interface so tests can inject a fake client."""

    model: str
    num_ctx: int
    num_predict: int

    def chat(
        self,
        *,
        system: str,
        user: str,
        seed: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResponse:
        ...


def get_ollama_base_url() -> str:
    raw = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
    if not raw:
        raw = "http://127.0.0.1:11434"
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


class OllamaClient:
    """Calls Ollama's local `/api/chat` endpoint with thinking disabled."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = DEFAULT_NUM_PREDICT,
        base_url: str | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.base_url = (base_url or get_ollama_base_url()).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        *,
        system: str,
        user: str,
        seed: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema

        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except OSError:
                pass
            return ChatResponse(
                content="",
                done_reason="",
                elapsed_seconds=time.perf_counter() - start,
                error=f"HTTP {exc.code}: {body or exc.reason}",
            )
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return ChatResponse(
                content="",
                done_reason="",
                elapsed_seconds=time.perf_counter() - start,
                error=f"{type(exc).__name__}: {exc}",
            )

        elapsed = time.perf_counter() - start
        message = raw.get("message") or {}
        content = message.get("content") if isinstance(message.get("content"), str) else ""
        thinking = (
            message.get("thinking") if isinstance(message.get("thinking"), str) else ""
        )
        done_reason = (
            raw.get("done_reason") if isinstance(raw.get("done_reason"), str) else ""
        )
        prompt_eval_count = raw.get("prompt_eval_count")
        eval_count = raw.get("eval_count")
        return ChatResponse(
            content=content,
            thinking=thinking,
            done_reason=done_reason,
            prompt_eval_count=(
                prompt_eval_count
                if isinstance(prompt_eval_count, int) and not isinstance(prompt_eval_count, bool)
                else None
            ),
            eval_count=(
                eval_count
                if isinstance(eval_count, int) and not isinstance(eval_count, bool)
                else None
            ),
            elapsed_seconds=elapsed,
        )


def check_ollama_model_ready(client: OllamaClient) -> None:
    """Verify Ollama is reachable and `client.model` is installed locally."""
    url = f"{client.base_url}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {client.base_url}. "
            f"Start Ollama first (e.g. `ollama serve`). Details: {exc}"
        ) from exc

    installed = [
        entry["name"]
        for entry in data.get("models", [])
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    ]
    matches = any(
        name == client.model
        or (":" not in client.model and name == f"{client.model}:latest")
        for name in installed
    )
    if not matches:
        available = ", ".join(installed) if installed else "none"
        raise RuntimeError(
            f"Ollama model {client.model!r} is not pulled. "
            f"Run `ollama pull {client.model}` first. Available: {available}."
        )
