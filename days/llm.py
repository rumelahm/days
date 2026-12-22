"""A tiny Ollama client (standard library only)."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Callable


class OllamaError(RuntimeError):
    pass


def strip_think(text: str) -> str:
    """Remove Qwen-style <think> blocks (also an unterminated one)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)
    return text.strip()


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: int = 600,
                 keep_alive: str = "15m"):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive

    # -- low level -----------------------------------------------------
    def _open(self, path: str, payload: dict | None, timeout: int | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            return urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise OllamaError(f"Ollama returned {exc.code}: {body[:300]}") from exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            raise OllamaError(
                f"Can't reach Ollama at {self.base_url}. Is it running? ({exc})"
            ) from exc

    # -- public --------------------------------------------------------
    def is_up(self) -> bool:
        try:
            with self._open("/api/tags", None, timeout=3):
                return True
        except OllamaError:
            return False

    def list_models(self) -> list[str]:
        with self._open("/api/tags", None, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m.get("name", "") for m in data.get("models", [])]

    def has_model(self, name: str) -> bool:
        have = self.list_models()
        return name in have or (":" not in name and f"{name}:latest" in have)

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        images: list[str] | None = None,
        num_ctx: int | None = None,
        temperature: float | None = None,
        think: bool | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        on_token: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> str:
        """Send a chat request and return the full reply text.

        `images` (base64 strings) are attached to the last user message.
        """
        msgs = [dict(m) for m in messages]
        if images:
            for msg in reversed(msgs):
                if msg.get("role") == "user":
                    msg["images"] = images
                    break
        options: dict = {}
        if num_ctx:
            options["num_ctx"] = num_ctx
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens:
            options["num_predict"] = max_tokens
        payload: dict = {
            "model": model,
            "messages": msgs,
            "stream": True,
            "keep_alive": self.keep_alive,
        }
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think
        if json_mode:
            payload["format"] = "json"

        parts: list[str] = []
        try:
            resp = self._open("/api/chat", payload)
        except OllamaError as exc:
            # Some models reject the "think" switch; retry once without it.
            if "think" in str(exc).lower() and "think" in payload:
                payload.pop("think")
                resp = self._open("/api/chat", payload)
            else:
                raise
        with resp:
            for raw in resp:
                if should_stop and should_stop():
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("error"):
                    raise OllamaError(str(event["error"]))
                piece = (event.get("message") or {}).get("content", "")
                if piece:
                    parts.append(piece)
                    if on_token:
                        on_token(piece)
                if event.get("done"):
                    break
        return strip_think("".join(parts))
