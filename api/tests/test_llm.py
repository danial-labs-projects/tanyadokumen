import json

import httpx
import pytest

from app.llm import GeminiClient, LLMError, OpenAICompatClient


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


def compat(handler):
    return OpenAICompatClient("groq-key", "llama-test", http=httpx.Client(transport=httpx.MockTransport(handler)),
                              base_url="https://api.groq.com/openai/v1")


def test_openai_compat_sends_bearer_and_messages():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": " Eight days [1]. "}, "finish_reason": "stop"}]})

    assert compat(handler).generate("be brief", "question") == "Eight days [1]."
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer groq-key"
    assert seen["body"]["model"] == "llama-test"
    assert seen["body"]["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "question"}]


@pytest.mark.parametrize("status,busy", [(429, True), (503, True), (401, False), (500, False)])
def test_openai_compat_http_errors(status, busy):
    with pytest.raises(LLMError) as err:
        compat(lambda r: httpx.Response(status, json={"error": {"message": "nope"}})).generate("s", "p")
    assert err.value.busy is busy


def test_openai_compat_empty_answer():
    with pytest.raises(LLMError, match="length"):
        compat(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})).generate("s", "p")


def test_groq_key_wins_over_gemini():
    from app.config import Settings
    from app.main import make_llm

    assert make_llm(Settings()) is None
    assert isinstance(make_llm(Settings(gemini_api_key="g")), GeminiClient)
    llm = make_llm(Settings(gemini_api_key="g", groq_api_key="q"))  # model listing fails offline: kept as set
    assert isinstance(llm, OpenAICompatClient) and llm.model == "openai/gpt-oss-120b"


def models_handler(ids, reply="ok"):
    seen = {}

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": i} for i in ids]})
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]})
    return handler, seen


def test_choose_model_keeps_available_and_falls_back():
    handler, _ = models_handler(["llama-3.1-8b-instant", "openai/gpt-oss-20b"])
    llm = compat(handler)
    assert llm.choose_model() == "openai/gpt-oss-20b"
    handler, _ = models_handler(["llama-test"])
    assert compat(handler).choose_model() == "llama-test"


def test_reasoning_model_gets_low_effort_and_think_tags_are_removed():
    handler, seen = models_handler([], reply="<think>hmm</think> Eight days [1].")
    llm = OpenAICompatClient("k", "openai/gpt-oss-120b", http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert llm.generate("s", "p", max_tokens=100) == "Eight days [1]."
    assert seen["body"]["reasoning_effort"] == "low" and seen["body"]["max_tokens"] == 2148
