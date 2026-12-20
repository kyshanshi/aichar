import httpx
import pytest

from aichar.llm_router import AllModelsFailed, ChatMessage, LLMError, OpenAICompatProvider
from aichar.storage import LLMCallRepo

from .conftest import FakeProvider, make_router, ok

MSGS = [ChatMessage("user", "hi")]


async def test_success_records_usage_and_cost(db, clock):
    p = FakeProvider([ok("hello", pt=1000, ct=500)])
    r = await make_router(db, clock, p).complete("chat_reply", MSGS)
    assert r.text == "hello" and r.model_name == "main"
    # prices: input 2 per million, output 8 per million
    assert r.cost == pytest.approx((1000 * 2 + 500 * 8) / 1_000_000)
    s = await LLMCallRepo(db).summary()
    assert (s.calls, s.failed, s.prompt_tokens, s.completion_tokens) == (1, 0, 1000, 500)
    assert p.calls[0]["model"] == "main-id"


async def test_retryable_error_is_retried_with_backoff(db, clock):
    p = FakeProvider([LLMError("timeout", retryable=True), ok("second try worked")])
    r = await make_router(db, clock, p, retries=1).complete("chat_reply", MSGS)
    assert r.text == "second try worked"
    assert clock.slept == [1.0]  # waiting between attempts uses the clock, so the test does not really wait
    s = await LLMCallRepo(db).summary()
    assert (s.calls, s.failed) == (2, 1)


async def test_non_retryable_error_skips_straight_to_fallback(db, clock):
    main = FakeProvider([LLMError("no key set", retryable=False)])
    router = make_router(db, clock, main, models=["main", "backup"], retries=3)
    # both models share one stand-in provider: the first call fails (not retryable), the second must already use the fallback model
    main.script = [LLMError("no key set", retryable=False), ok("answer from the fallback model")]
    r = await router.complete("chat_reply", MSGS)
    assert r.model_name == "backup"
    assert [c["model"] for c in main.calls] == ["main-id", "backup-id"]  # no pointless retries on the main model
    assert clock.slept == []


async def test_all_models_failed(db, clock):
    p = FakeProvider([LLMError("503", retryable=True)])
    with pytest.raises(AllModelsFailed, match="503"):
        await make_router(db, clock, p, models=["main", "backup"], retries=1).complete("chat_reply", MSGS)
    assert len(p.calls) == 4  # 2 models x (1 call + 1 retry)
    assert (await LLMCallRepo(db).summary()).failed == 4


async def test_unknown_task(db, clock):
    with pytest.raises(AllModelsFailed, match="no route configured"):
        await make_router(db, clock, FakeProvider([ok()])).complete("nope", MSGS)


# ---- OpenAI-compatible API: real request and parsing code on top of a fake HTTP layer ----

def provider(handler, key="sk-test") -> OpenAICompatProvider:
    return OpenAICompatProvider(base_url="http://llm.test/v1/", api_key=key, http_transport=httpx.MockTransport(handler))


async def call(p: OpenAICompatProvider):
    return await p.complete(model="m", messages=MSGS, max_tokens=64, temperature=0.5, timeout_s=5)


async def test_openai_compat_request_and_response():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        import json

        seen["url"] = str(req.url)
        seen["auth"] = req.headers["authorization"]
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "hey"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        })

    r = await call(provider(handler))
    assert (r.text, r.prompt_tokens, r.completion_tokens) == ("hey", 7, 3)
    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert seen["body"]["max_tokens"] == 64


@pytest.mark.parametrize("status,retryable", [(429, True), (500, True), (503, True), (400, False), (401, False)])
async def test_openai_compat_http_errors(status, retryable):
    with pytest.raises(LLMError) as ei:
        await call(provider(lambda req: httpx.Response(status, text="err")))
    assert ei.value.retryable is retryable


async def test_openai_compat_timeout_malformed_and_empty():
    def timeout(req):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMError) as ei:
        await call(provider(timeout))
    assert ei.value.retryable

    with pytest.raises(LLMError, match="unexpected response format"):
        await call(provider(lambda req: httpx.Response(200, json={"oops": 1})))
    with pytest.raises(LLMError, match="returned nothing"):
        await call(provider(lambda req: httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})))


async def test_missing_api_key_fails_fast_without_network():
    def handler(req):
        raise AssertionError("without a key no request may be sent")

    with pytest.raises(LLMError, match="no API key") as ei:
        await call(provider(handler, key=""))
    assert not ei.value.retryable


def test_cached_tokens_from_usage():
    """Cached tokens: both common field names are understood; 0 if there is none."""
    from aichar.llm_router.provider import cached_from_usage
    assert cached_from_usage({"prompt_cache_hit_tokens": 900, "prompt_tokens": 1000}) == 900
    assert cached_from_usage({"prompt_tokens_details": {"cached_tokens": 50}}) == 50
    assert cached_from_usage({"prompt_tokens": 10}) == 0
    assert cached_from_usage({"prompt_tokens_details": None}) == 0
