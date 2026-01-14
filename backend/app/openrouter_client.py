from __future__ import annotations

import json
from dataclasses import dataclass
from collections.abc import Iterator
from typing import Any

import httpx


@dataclass(slots=True)
class OpenRouterClient:
    api_key: str
    base_url: str = "https://openrouter.ai/api/v1"
    timeout_s: float = 30.0

    def chat_completions(self, *, model: str, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        """
        Minimal OpenRouter chat-completions call.
        Docs: https://openrouter.ai/docs
        """
        self.api_key = (self.api_key or "").strip()
        if not self.api_key:
            raise RuntimeError("OpenRouter API key is not configured (OPENROUTER_API_KEY).")
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            # Recommended by OpenRouter for attribution / routing.
            "HTTP-Referer": "http://localhost",
            "X-Title": "AI Poker (local)",
        }
        payload: dict[str, Any] = {"model": model, "messages": messages, **kwargs}
        with httpx.Client(timeout=self.timeout_s) as client:
            r = client.post(url, headers=headers, json=payload)
            try:
                r.raise_for_status()
            except httpx.HTTPStatusError as e:
                body = (e.response.text or "").strip()
                raise RuntimeError(
                    f"OpenRouter HTTP {e.response.status_code} for {url}. Response: {body[:1200]}"
                ) from e
            return r.json()

    def chat_completions_stream(
        self, *, model: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> Iterator[str]:
        """
        Streaming OpenRouter chat-completions.
        Yields text deltas (choices[0].delta.content) as they arrive.
        """
        self.api_key = (self.api_key or "").strip()
        if not self.api_key:
            raise RuntimeError("OpenRouter API key is not configured (OPENROUTER_API_KEY).")
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "AI Poker (local)",
        }
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True, **kwargs}

        # Stream responses as Server-Sent Events ("data: {json}").
        with httpx.Client(timeout=None) as client:
            with client.stream("POST", url, headers=headers, json=payload) as r:
                try:
                    r.raise_for_status()
                except httpx.HTTPStatusError as e:
                    body = (e.response.text or "").strip()
                    raise RuntimeError(
                        f"OpenRouter HTTP {e.response.status_code} for {url} (stream). Response: {body[:1200]}"
                    ) from e
                for line in r.iter_lines():
                    if not line:
                        continue
                    s = line.strip()
                    if not s.startswith("data:"):
                        continue
                    data = s[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                        choice0 = (obj.get("choices") or [{}])[0]
                        delta = choice0.get("delta") or {}
                        content = delta.get("content")
                        if content:
                            yield str(content)
                    except Exception:
                        continue


def extract_json_object(text: str) -> dict[str, Any]:
    """
    Best-effort: extract a JSON object from model output.
    Accepts plain JSON or fenced ```json blocks.
    """
    s = (text or "").strip()
    if not s:
        raise ValueError("Empty model output.")

    # Strip fenced blocks.
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    try:
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError("JSON is not an object.")
        return obj
    except Exception:
        pass

    # Fallback: take substring between first "{" and last "}".
    i = s.find("{")
    j = s.rfind("}")
    if i == -1 or j == -1 or j <= i:
        raise ValueError("No JSON object found in output.")
    sub = s[i : j + 1]
    obj = json.loads(sub)
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object.")
    return obj

