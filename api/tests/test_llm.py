import json

import httpx
import pytest

from app.llm import GeminiClient, LLMError


def client(handler):
    return GeminiClient("test-key", "gemini-test", http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_sends_system_instruction_and_key_and_reads_text():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers["x-goog-api-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [
            {"text": "thinking...", "thought": True}, {"text": "Eight days "}, {"text": "[1]."}]}, "finishReason": "STOP"}]})

    out = client(handler).generate("be brief", "question")
    assert out == "Eight days [1]."
    assert seen["url"].endswith("/v1beta/models/gemini-test:generateContent")
    assert seen["key"] == "test-key"
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert seen["body"]["contents"][0]["parts"][0]["text"] == "question"


@pytest.mark.parametrize("status,busy", [(429, True), (503, True), (400, False), (500, False)])
def test_http_errors(status, busy):
    with pytest.raises(LLMError) as err:
        client(lambda r: httpx.Response(status, json={})).generate("s", "p")
    assert err.value.busy is busy


def test_blocked_prompt_and_empty_answer():
    with pytest.raises(LLMError, match="SAFETY"):
        client(lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})).generate("s", "p")
    with pytest.raises(LLMError, match="MAX_TOKENS"):
        client(lambda r: httpx.Response(200, json={"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]})).generate("s", "p")


def test_network_error_is_busy():
    def handler(request):
        raise httpx.ConnectError("down")

    with pytest.raises(LLMError) as err:
        client(handler).generate("s", "p")
    assert err.value.busy
