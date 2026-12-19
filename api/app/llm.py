"""Small LLM clients over plain REST: Gemini, and any OpenAI-compatible API such as Groq.
One dependency (httpx), easy to fake in tests."""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

log = logging.getLogger("tanyadokumen")

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GROQ_URL = "https://api.groq.com/openai/v1"


class LLMError(RuntimeError):
    def __init__(self, message: str, busy: bool = False):
        super().__init__(message)
        self.busy = busy


class LLM(Protocol):
    model: str

    def generate(self, system: str, prompt: str, max_tokens: int = 2048) -> str: ...


class GeminiClient:
    def __init__(self, api_key: str, model: str, http: httpx.Client | None = None, base_url: str = BASE_URL):
        self.model = model
        self._key = api_key
        self._base = base_url.rstrip("/")
        self._http = http or httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0))

    def generate(self, system: str, prompt: str, max_tokens: int = 2048) -> str:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": max_tokens},
        }
        try:
            res = self._http.post(
                f"{self._base}/models/{self.model}:generateContent",
                json=body,
                headers={"x-goog-api-key": self._key},
            )
        except httpx.HTTPError as exc:
            raise LLMError("Could not reach the AI service.", busy=True) from exc
        if res.status_code >= 400:
            log.warning("Gemini %s on %s: %s", res.status_code, self.model, _error_reason(res))
        if res.status_code in (429, 503):
            raise LLMError("The AI service is busy. Try again in a minute.", busy=True)
        if res.status_code >= 400:
            raise LLMError(f"The AI service returned HTTP {res.status_code}.")
        data = res.json()
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if block:
            raise LLMError(f"The AI service refused this question ({block}).")
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("The AI service returned no answer.")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if not text:
            reason = candidates[0].get("finishReason", "unknown")
            raise LLMError(f"The AI service returned an empty answer ({reason}).")
        return text

    def list_models(self) -> list[str]:
        res = self._http.get(f"{self._base}/models", headers={"x-goog-api-key": self._key}, params={"pageSize": 200})
        res.raise_for_status()
        return [m["name"].removeprefix("models/") for m in res.json().get("models", [])]



class OpenAICompatClient:
    """Chat Completions client for OpenAI-compatible APIs (Groq by default)."""

    def __init__(self, api_key: str, model: str, http: httpx.Client | None = None, base_url: str = GROQ_URL):
        self.model = model
        self._key = api_key
        self._base = base_url.rstrip("/")
        self._http = http or httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0))

    def generate(self, system: str, prompt: str, max_tokens: int = 2048) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        try:
            res = self._http.post(f"{self._base}/chat/completions", json=body,
                                  headers={"Authorization": f"Bearer {self._key}"})
        except httpx.HTTPError as exc:
            raise LLMError("Could not reach the AI service.", busy=True) from exc
        if res.status_code >= 400:
            log.warning("LLM %s on %s: %s", res.status_code, self.model, _error_reason(res))
        if res.status_code in (429, 503):
            raise LLMError("The AI service is busy. Try again in a minute.", busy=True)
        if res.status_code >= 400:
            raise LLMError(f"The AI service returned HTTP {res.status_code}.")
        choices = res.json().get("choices") or []
        if not choices:
            raise LLMError("The AI service returned no answer.")
        text = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not text:
            reason = choices[0].get("finish_reason", "unknown")
            raise LLMError(f"The AI service returned an empty answer ({reason}).")
        return text

    def list_models(self) -> list[str]:
        res = self._http.get(f"{self._base}/models", headers={"Authorization": f"Bearer {self._key}"})
        res.raise_for_status()
        return [m["id"] for m in res.json().get("data", [])]


def _error_reason(res: httpx.Response) -> str:
    """The provider's own error status and message, for the server log. Never contains the key."""
    try:
        err = res.json().get("error") or {}
        return f"{err.get('status') or err.get('type') or ''} {err.get('message', '')}".strip()[:500] or res.text[:300]
    except ValueError:
        return res.text[:300]
