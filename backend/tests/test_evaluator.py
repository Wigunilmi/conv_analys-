import io
import json
from email.message import Message
from pathlib import Path
import urllib.error

import pytest

from cqa import evaluator
from cqa.evaluator import build_prompt, evaluate, vote
from cqa.scoring import compute_totals

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = json.loads((ROOT / "test" / "fixtures" / "prompts.json").read_text())
CL = {f: json.loads((ROOT / "checklists" / f"{f}.json").read_text()) for f in ("chat", "call")}


@pytest.fixture(autouse=True)
def reset_key_pool(monkeypatch):
    monkeypatch.setattr(evaluator, "_KEY_POOL", None)


@pytest.mark.parametrize("i", range(len(PROMPTS)))
def test_prompt_parity_with_js(i):
    c = PROMPTS[i]
    assert build_prompt(c["conv"], CL[c["checklist_id"]], examples=c.get("examples")) == c["prompt"]


def test_mock_evaluate_runs_and_scores(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEYS", raising=False)
    conv = next(p["conv"] for p in PROMPTS if p["conv"]["channel"] == "voice call")
    out = evaluate(conv, CL["call"])
    t = compute_totals(CL["call"], out["results"])
    assert out["model"].startswith("MOCK") and "facts" in out
    assert t["critical_errors"] == ["c08_gross"]  # synthetic call offers a paid private consultation


def test_vote_majority_and_median():
    cl = {"criteria": [{"id": "a", "type": "binary"}, {"id": "s", "type": "scale", "scale": {"min": 0, "max": 10}}]}
    runs = [[{"criterion_id": "a", "na": False, "answer": a}, {"criterion_id": "s", "na": False, "score": s}] for a, s in (("yes", 10), ("no", 7), ("yes", 4))]
    v = {r["criterion_id"]: r for r in vote(cl, runs)}
    assert v["a"]["answer"] == "yes" and v["a"]["confidence"] == 0.67
    assert v["s"]["score"] == 7


def test_llm_retries_on_429_timeout_and_succeeds(monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(evaluator.time, "sleep", lambda _: None)

    def fake_post(prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError("https://api.example/v1", 429, "Too Many Requests", {}, io.BytesIO(b"rate limit"))
        if calls["n"] == 2:
            raise TimeoutError("timed out")
        return {"choices": [{"message": {"content": '{"results": []}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    monkeypatch.setattr(evaluator, "_post", fake_post)
    out = evaluator._call({"system": "s", "user": "u"})
    assert calls["n"] == 3
    assert out["json"] == {"results": []}


def test_llm_does_not_retry_on_401(monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(evaluator.time, "sleep", lambda _: None)

    def fake_post(prompt):
        calls["n"] += 1
        raise urllib.error.HTTPError("https://api.example/v1", 401, "Unauthorized", {}, io.BytesIO(b"bad key"))

    monkeypatch.setattr(evaluator, "_post", fake_post)
    with pytest.raises(RuntimeError, match="LLM 401"):
        evaluator._call({"system": "s", "user": "u"})
    assert calls["n"] == 1


def test_llm_http_error_includes_safe_provider_details_and_request_context(monkeypatch):
    secret = "secret-api-key"
    monkeypatch.setenv("LLM_API_KEY", secret)
    monkeypatch.setenv("LLM_MODEL", "test-model")
    response = {
        "error": {
            "code": "model_not_found",
            "message": f"Unknown model; authorization: Bearer {secret}",
        }
    }

    def fake_post(prompt):
        raise urllib.error.HTTPError(
            "https://api.example/v1/chat/completions?api_key=" + secret,
            404,
            "Not Found",
            {},
            io.BytesIO(json.dumps(response).encode()),
        )

    monkeypatch.setattr(evaluator, "_post", fake_post)
    with pytest.raises(RuntimeError) as error:
        evaluator._call_once({"system": "s", "user": "u"})

    message = str(error.value)
    assert "LLM 404" in message
    assert "model=test-model" in message
    assert "https://api.example/v1/chat/completions?api_key=%5BREDACTED%5D" in message
    assert "error.code=model_not_found" in message
    assert "error.message=Unknown model" in message
    assert secret not in message
    assert "authorization" not in message.lower()
    assert "Bearer" not in message


def test_parse_api_keys_merges_deduplicates_and_preserves_legacy_setting():
    assert evaluator.parse_api_keys({
        "LLM_API_KEYS": " first , second,first,, ",
        "LLM_API_KEY": " second ",
    }) == ["first", "second"]
    assert evaluator.parse_api_keys({"LLM_API_KEY": " legacy "}) == ["legacy"]
    assert evaluator.parse_api_keys({}) == []


@pytest.mark.parametrize("status", [401, 402, 403])
def test_post_disables_rejected_key_and_uses_next(monkeypatch, status):
    monkeypatch.setenv("LLM_API_KEYS", "first-key,second-key")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    authorizations = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return b'{"choices":[{"message":{"content":"{}"}}]}'

    def fake_urlopen(request, timeout):
        authorization = request.get_header("Authorization")
        authorizations.append(authorization)
        if authorization == "Bearer first-key":
            raise urllib.error.HTTPError(request.full_url, status, "rejected", {}, io.BytesIO(b""))
        return Response()

    monkeypatch.setattr(evaluator.urllib.request, "urlopen", fake_urlopen)
    evaluator._post({"system": "s", "user": "u"})

    assert authorizations == ["Bearer first-key", "Bearer second-key"]


def test_post_cools_down_rate_limited_key_and_uses_another(monkeypatch):
    monkeypatch.setenv("LLM_API_KEYS", "limited-key,available-key")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    authorizations = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return b'{"choices":[{"message":{"content":"{}"}}]}'

    def fake_urlopen(request, timeout):
        authorization = request.get_header("Authorization")
        authorizations.append(authorization)
        if authorization == "Bearer limited-key":
            headers = Message()
            headers["Retry-After"] = "120"
            raise urllib.error.HTTPError(request.full_url, 429, "rate limited", headers, io.BytesIO(b""))
        return Response()

    monkeypatch.setattr(evaluator.urllib.request, "urlopen", fake_urlopen)
    evaluator._post({"system": "s", "user": "u"})
    evaluator._post({"system": "s", "user": "u"})

    assert authorizations == ["Bearer limited-key", "Bearer available-key", "Bearer available-key"]


def test_post_raises_safe_error_when_all_keys_are_rejected(monkeypatch):
    secrets = ["secret-first", "secret-second"]
    monkeypatch.setenv("LLM_API_KEYS", ",".join(secrets))
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def fake_urlopen(request, timeout):
        secret = request.get_header("Authorization").removeprefix("Bearer ")
        raise urllib.error.HTTPError(
            request.full_url, 401, f"unauthorized for {secret}", {}, io.BytesIO(secret.encode())
        )

    monkeypatch.setattr(evaluator.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(evaluator.LLMKeyPoolExhausted) as error:
        conv = PROMPTS[0]["conv"]
        evaluate(conv, CL["call" if conv["channel"] == "voice call" else "chat"])

    assert "exhausted" in str(error.value)
    assert all(secret not in str(error.value) for secret in secrets)


def test_post_raises_immediately_when_all_keys_are_on_cooldown(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "single-rate-limited-key")
    monkeypatch.delenv("LLM_API_KEYS", raising=False)

    def fake_urlopen(request, timeout):
        headers = Message()
        headers["Retry-After"] = "60"
        raise urllib.error.HTTPError(request.full_url, 429, "rate limited", headers, io.BytesIO(b""))

    monkeypatch.setattr(evaluator.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(evaluator.LLMKeyPoolExhausted, match="cooldown"):
        evaluator._post({"system": "s", "user": "u"})
