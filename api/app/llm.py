"""A small Gemini client over the REST API. One dependency (httpx), easy to fake in tests."""

from __future__ import annotations

from typing import Protocol

import httpx

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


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
