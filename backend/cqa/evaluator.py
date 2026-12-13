"""LLM judge — Python port of lib/evaluator.mjs. Plug into FastAPI as:

    from cqa.evaluator import evaluate
    result = await run_in_threadpool(evaluate, conversation, checklist)

Pipeline: facts (code) → LLM judge (OpenAI-compatible, strict JSON) → sanitize (+1 repair retry)
→ optional majority vote over LLM_VOTES runs (agreement = confidence) → scoring.py computes numbers.
No configured LLM API keys → MOCK heuristics from the same facts (UI works offline).

Env: LLM_API_KEYS (comma-separated) or LLM_API_KEY, LLM_BASE_URL (default OpenAI), LLM_MODEL, LLM_VOTES (1), LLM_TEMPERATURE (0),
     LLM_PRICE_IN / LLM_PRICE_OUT (USD per 1M tokens, for the cost estimate).
Prompt texts are shared with the JS reference: /prompts/*.md.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import timezone
from email.utils import parsedate_to_datetime
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .facts import extract_facts, facts_text
from .pii import mask_conversation_pii
from .sanitize import sanitize

PROMPT_VERSION = "2026-11-07.3"
_PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
PROMPT = {k: (_PROMPTS / f).read_text(encoding="utf-8") for k, f in
          {"system": "judge_system.md", "call": "call_rules.md", "guidance": "guidance.md"}.items()}


def numbered(transcript: list[dict]) -> str:
    return "\n".join(f"[{i}] {t.get('timestamp')} {str(t.get('speaker')).upper()}: {t.get('text')}" for i, t in enumerate(transcript))


def examples_text(examples: list[dict] | None) -> str:
    """Few-shot calibration from team reference labels of OTHER dialogs: [{"conv": {...}, "gold": {criterion_id: value}}]."""
    if not examples:
        return ""
    parts = []
    for k, e in enumerate(examples):
        tr = e["conv"]["transcript"]
        if len(tr) > 40:
            tr = tr[:40] + [{"timestamp": "…", "speaker": "system", "text": f"(ещё {len(e['conv']['transcript']) - 40} реплик)"}]
        parts.append(f"--- Пример {k + 1} ({e['conv'].get('channel')}, {e['conv'].get('language')}) ---\n{numbered(tr)}\n"
                     f"Эталон: {json.dumps(e['gold'], ensure_ascii=False, separators=(',', ':'))}")
    return "ПРИМЕРЫ ЭТАЛОННОЙ РАЗМЕТКИ (команда QA, другие диалоги):\n" + "\n\n".join(parts) + "\n\n"


def build_prompt(conv: dict, checklist: dict, facts: dict | None = None, examples: list[dict] | None = None) -> dict:
    conv = mask_conversation_pii(conv)
    facts = facts or extract_facts(conv)
    crit = []
    for c in checklist["criteria"]:
        d = {"id": c["id"], "name": c["text"], "rule_yes": c.get("description") or None, "type": c["type"]}
        if c["type"] == "scale":
            d["allowed_scores"] = c["scale"].get("steps") or f"integer {c['scale']['min']}..{c['scale']['max']}"
        d["na_allowed"] = bool(c.get("na_allowed"))
        if c.get("na_allowed") and c.get("na_rule"):
            d["na_condition"] = c["na_rule"]
        if c.get("critical_on") == "yes":
            d["yes_means_violation"] = True
        crit.append({k: v for k, v in d.items() if v is not None})
    is_call = conv.get("channel") == "voice call"
    system = (PROMPT["system"]
              .replace("{{CALL_RULES}}", PROMPT["call"] if is_call else "")
              .replace("{{GUIDANCE}}", PROMPT["guidance"].replace("{{INSTRUCTIONS}}", checklist["instructions"]) if checklist.get("instructions") else ""))
    user = (f"{examples_text(examples)}ЧЕК-ЛИСТ:\n{json.dumps(crit, ensure_ascii=False, indent=1)}\n\nФАКТЫ:\n{facts_text(facts)}\n\n"
            f"ДИАЛОГ ({conv.get('channel')}, {conv.get('language')}):\n{numbered(conv['transcript'])}")
    return {"system": system, "user": user}


_JSON_MODE = {"on": os.getenv("LLM_JSON_MODE", "1") != "0"}
_SEMAPHORE_LOCK = threading.Lock()
_SEMAPHORE: tuple[int, threading.Semaphore] | None = None
_KEY_POOL_LOCK = threading.Lock()
_KEY_POOL: KeyPool | None = None


class _RetryableLLMError(RuntimeError):
    """Transient LLM API error eligible for exponential backoff retry."""


class LLMKeyPoolExhausted(RuntimeError):
    """No LLM API key is currently available."""


def parse_api_keys(environ: Mapping[str, str] | None = None) -> list[str]:
    """Read comma-separated keys and the legacy single-key setting, preserving order."""
    settings = os.environ if environ is None else environ
    configured = [*settings.get("LLM_API_KEYS", "").split(","), settings.get("LLM_API_KEY", "")]
    return list(dict.fromkeys(key.strip() for key in configured if key.strip()))


class KeyPool:
    """Thread-safe key rotation with permanent disable and temporary cooldown states."""

    def __init__(self, keys: list[str]):
        self._keys = tuple(keys)
        self._lock = threading.Lock()
        self._disabled: set[int] = set()
        self._cooldown_until: dict[int, float] = {}
        self._next_index = 0

    def acquire(self, excluded: set[int] | None = None) -> tuple[int, str] | None:
        excluded = excluded or set()
        now = time.monotonic()
        with self._lock:
            for offset in range(len(self._keys)):
                index = (self._next_index + offset) % len(self._keys)
                if index in excluded or index in self._disabled or self._cooldown_until.get(index, 0) > now:
                    continue
                self._next_index = (index + 1) % len(self._keys)
                return index, self._keys[index]
        return None

    def disable(self, index: int) -> None:
        with self._lock:
            self._disabled.add(index)

    def cool_down(self, index: int, seconds: float) -> None:
        with self._lock:
            self._cooldown_until[index] = time.monotonic() + max(0, seconds)


def _configured_key_pool() -> KeyPool | None:
    global _KEY_POOL
    keys = parse_api_keys()
    if not keys:
        return None
    with _KEY_POOL_LOCK:
        if _KEY_POOL is None or _KEY_POOL._keys != tuple(keys):
            _KEY_POOL = KeyPool(keys)
        return _KEY_POOL


def _retry_after_seconds(error: urllib.error.HTTPError) -> float:
    value = error.headers.get("Retry-After") if error.headers else None
    if value:
        try:
            seconds = float(value)
            if math.isfinite(seconds):
                return max(0, seconds)
        except ValueError:
            pass
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0, retry_at.timestamp() - time.time())
        except (OverflowError, TypeError, ValueError):
            pass
    return 45


def _llm_semaphore() -> threading.Semaphore:
    global _SEMAPHORE
    limit = max(1, int(os.getenv("LLM_CONCURRENCY", "4")))
    with _SEMAPHORE_LOCK:
        if _SEMAPHORE is None or _SEMAPHORE[0] != limit:
            _SEMAPHORE = (limit, threading.Semaphore(limit))
        return _SEMAPHORE[1]


def extract_json(text: str) -> str:
    """Tolerates ```json fences and text around the object (providers without JSON mode)."""
    t = re.sub(r"```(json)?", "", text, flags=re.I).strip()
    a, b = t.find("{"), t.rfind("}")
    return t[a:b + 1] if a >= 0 and b > a else t


def _post(prompt: dict) -> dict:
    pool = _configured_key_pool()
    if pool is None:
        raise LLMKeyPoolExhausted("LLM_API_KEYS/LLM_API_KEY is not configured") from None
    payload = {
        "model": os.getenv("LLM_MODEL", "gpt-4.1-mini"),
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0")),
        "messages": [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": prompt["user"]}],
    }
    if _JSON_MODE["on"]:
        payload["response_format"] = {"type": "json_object"}
    timeout = float(os.getenv("LLM_TIMEOUT", "60"))
    excluded: set[int] = set()
    while True:
        selected = pool.acquire(excluded)
        if selected is None:
            raise LLMKeyPoolExhausted(
                "LLM API key pool exhausted: all configured keys are disabled or on cooldown"
            ) from None
        index, key = selected
        req = urllib.request.Request(
            f"{os.getenv('LLM_BASE_URL', 'https://api.openai.com/v1').rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"content-type": "application/json", "authorization": f"Bearer {key}"},
        )
        try:
            with _llm_semaphore():
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code not in (401, 402, 403, 429):
                raise
            error.close()
            excluded.add(index)
            if error.code == 429:
                pool.cool_down(index, _retry_after_seconds(error))
            else:
                pool.disable(index)


def _redact_error_value(value: str) -> str:
    for key in parse_api_keys():
        for candidate in {key, urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key, safe="")}:
            if "%" in candidate:
                value = re.sub(re.escape(candidate), "[REDACTED]", value, flags=re.I)
            else:
                value = value.replace(candidate, "[REDACTED]")
    value = re.sub(r"(?i)authorization\s*[:=]\s*(?:bearer\s+)?[^\s,;]+", "[REDACTED]", value)
    value = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [REDACTED]", value)
    value = re.sub(r"(?i)(api[_-]?key\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", value)
    return value[:1000]


def _safe_error_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    sensitive_params = {
        "key", "api_key", "api-key", "apikey", "x-api-key", "token", "access_token",
        "auth", "authorization", "secret", "client_secret", "password", "credential",
    }
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    safe_query = [
        (name, "[REDACTED]" if name.lower() in sensitive_params else value)
        for name, value in query
    ]
    safe_url = urllib.parse.urlunsplit((
        parsed.scheme, netloc, parsed.path, urllib.parse.urlencode(safe_query), ""
    ))
    for key in parse_api_keys():
        safe_url = safe_url.replace(key, "[REDACTED]")
        safe_url = safe_url.replace(urllib.parse.quote(key, safe=""), "[REDACTED]")
    return safe_url[:1000]


def _provider_error_details(body: bytes) -> str:
    try:
        response = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return ""
    error = response.get("error") if isinstance(response, dict) else None
    if not isinstance(error, dict):
        return ""
    details = []
    code = error.get("code")
    if isinstance(code, (str, int)):
        details.append(f"error.code={_redact_error_value(str(code))}")
    message = error.get("message")
    if isinstance(message, str):
        details.append(f"error.message={_redact_error_value(message)}")
    return "; ".join(details)


def _raise_http_error(err: urllib.error.HTTPError, body: bytes | None = None) -> None:
    if body is None:
        body = err.read(64 * 1024)
    model = _redact_error_value(os.getenv("LLM_MODEL", "gpt-4.1-mini"))
    url = _safe_error_url(err.url) if err.url else "unknown"
    details = _provider_error_details(body)
    context = f"model={model}, url={url}"
    if details:
        context = f"{context}, {details}"
    if err.code == 429 or err.code >= 500:
        raise _RetryableLLMError(f"LLM {err.code}: temporary provider error ({context})") from None
    if err.code in (401, 402, 403):
        raise RuntimeError(f"LLM {err.code}: credentials rejected ({context})") from None
    raise RuntimeError(f"LLM {err.code}: request failed ({context})") from None


def _call_once(prompt: dict) -> dict:
    try:
        j = _post(prompt)
    except urllib.error.HTTPError as e:
        body = e.read(64 * 1024)
        body_text = body.decode("utf-8", "replace")
        if e.code == 400 and _JSON_MODE["on"] and re.search("response_format|json", body_text, re.I):
            _JSON_MODE["on"] = False  # provider without JSON mode: rely on the prompt
            try:
                j = _post(prompt)
            except urllib.error.HTTPError as e2:
                _raise_http_error(e2)
        else:
            _raise_http_error(e, body)
    text = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    try:
        parsed = json.loads(extract_json(text))
    except json.JSONDecodeError as e:
        raise _RetryableLLMError("LLM returned invalid JSON") from e
    return {"json": parsed, "text": text, "usage": j.get("usage") or {}}


@retry(
    retry=retry_if_exception_type((_RetryableLLMError, urllib.error.URLError, TimeoutError, OSError)),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(5),
    sleep=lambda seconds: time.sleep(seconds),
    reraise=True,
)
def _call(prompt: dict) -> dict:
    return _call_once(prompt)


def _one_run(conv: dict, checklist: dict, prompt: dict) -> dict:
    r = _call(prompt)
    results, problems = sanitize(conv, checklist, r["json"])
    usage, text, repaired = r["usage"], r["text"], bool(problems)
    if problems:
        r2 = _call({**prompt, "user": f"{prompt['user']}\n\nВ прошлом ответе были ошибки: {'; '.join(problems)}. Верни полный исправленный JSON."})
        usage = {"prompt_tokens": usage.get("prompt_tokens", 0) + r2["usage"].get("prompt_tokens", 0),
                 "completion_tokens": usage.get("completion_tokens", 0) + r2["usage"].get("completion_tokens", 0)}
        text = r2["text"]
        results, problems = sanitize(conv, checklist, r2["json"])
    return {"results": results, "problems": problems, "usage": usage, "raw": text, "repaired": repaired}


def vote(checklist: dict, runs: list[list[dict]]) -> list[dict]:
    """Majority per criterion; scale without a majority → median step; agreement share = confidence."""
    if len(runs) == 1:
        return runs[0]
    out = []
    for c in checklist["criteria"]:
        rs = [next(x for x in run if x["criterion_id"] == c["id"]) for run in runs]

        def key(r):
            return "na" if r["na"] else f"s{r['score']}" if c["type"] == "scale" else r["answer"]

        counts: dict[str, int] = {}
        for r in rs:
            counts[key(r)] = counts.get(key(r), 0) + 1
        best_k, best_n = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if c["type"] == "scale" and best_n * 2 <= len(rs) and all(not r["na"] for r in rs):
            med = sorted(r["score"] for r in rs)[len(rs) // 2]
            best_k, best_n = f"s{med}", sum(1 for r in rs if r["score"] == med)
        pick = next(r for r in rs if key(r) == best_k)
        out.append({**pick, "confidence": round(best_n / len(rs), 2), "votes": [key(r) for r in rs]})
    return out


def evaluate(conv: dict, checklist: dict, examples: list[dict] | None = None) -> dict:
    facts = extract_facts(conv)
    if not parse_api_keys():
        return {**_mock(conv, checklist, facts), "facts": facts, "model": "MOCK (без ключа модели)", "cost_usd": 0, "prompt_version": PROMPT_VERSION}
    prompt = build_prompt(conv, checklist, facts, examples)
    n = max(1, int(os.getenv("LLM_VOTES", "1")))
    with ThreadPoolExecutor(max_workers=n) as ex:
        runs = list(ex.map(lambda _: _one_run(conv, checklist, prompt), range(n)))
    usage = {"prompt_tokens": sum(r["usage"].get("prompt_tokens", 0) for r in runs),
             "completion_tokens": sum(r["usage"].get("completion_tokens", 0) for r in runs)}
    cost = (usage["prompt_tokens"] * float(os.getenv("LLM_PRICE_IN", "0")) + usage["completion_tokens"] * float(os.getenv("LLM_PRICE_OUT", "0"))) / 1e6
    return {
        "results": vote(checklist, [r["results"] for r in runs]),
        "problems": [p for r in runs for p in r["problems"]],
        "facts": facts, "model": os.getenv("LLM_MODEL", "gpt-4.1-mini"), "votes": n, "usage": usage, "cost_usd": round(cost, 5),
        "prompt_version": PROMPT_VERSION, "examples": [e["conv"]["conversation_id"] for e in (examples or [])],
        "trace": {"system": prompt["system"], "user": prompt["user"], "raw": [r["raw"] for r in runs], "repaired": any(r["repaired"] for r in runs)},
    }


def _mock(conv: dict, checklist: dict, f: dict) -> dict:
    ops = [{**t, "i": i} for i, t in enumerate(conv["transcript"]) if t.get("speaker") == "operator"]
    span = f"{ops[0]['i']}-{ops[-1]['i']}" if ops else ""

    def pas(c, ok):
        return {"score": c["scale"]["max"] if ok else c["scale"]["min"]} if c["type"] == "scale" else {"answer": "yes" if ok else "no"}

    results = []
    for c in checklist["criteria"]:
        base = {"criterion_id": c["id"], "na": False, "na_reason": "", "evidence_ids": [], "checked_span": "", "explanation": "", "confidence": None}
        cid = c["id"]
        if not ops:
            r = {**base, "na": True, "na_reason": "Оператор не подключался к диалогу."} if c.get("na_allowed") else {**base, **pas(c, False), "checked_span": f"0-{len(conv['transcript']) - 1}", "explanation": "Реплик оператора нет."}
        elif re.search("contact|greeting", cid):
            ok = bool(f["first_reply_has_greeting"] and f["first_reply_has_introduction"] and (not f["client_language"] or f["first_reply_language"] == f["client_language"]))
            r = {**base, **pas(c, ok), "evidence_ids": [f["first_operator_idx"]], "explanation": "Оператор поздоровался на языке клиента и представился в первом ответе." if ok else "В первом ответе нет приветствия, имени или он не на языке клиента."}
        elif "identification" in cid:
            r = {**base, "answer": "yes", "evidence_ids": [f["events"]["identity_verified"]], "explanation": "Есть системное подтверждение личности."} if f["events"]["identity_verified"] >= 0 else {**base, "na": True, "na_reason": "MOCK: проверка личности не требовалась (нет защищённого действия)."}
        elif "closing" in cid:
            if f["ended_by"] == "connection_lost":
                r = {**base, "na": True, "na_reason": "Связь оборвалась до завершения."}
            else:
                ok = f["farewell_idx"] is not None
                r = {**base, **pas(c, ok), "evidence_ids": [f["farewell_idx"]] if ok else [f["last_operator_idx"]], "checked_span": "" if ok else span, "explanation": "Оператор попрощался." if ok else "Прощания не найдено."}
        elif "management" in cid and any(not w["warned"] for w in f["long_waits"]):
            r = {**base, "score": 7, "evidence_ids": [f["long_waits"][0]["to"]], "explanation": "Пауза более 3 минут без предупреждения."}
        elif c.get("critical_on") == "yes":
            r = ({**base, "answer": "yes", "evidence_ids": [h["idx"] for h in f["gross_hints"]], "explanation": "Найдено: " + ", ".join(h["kind"] for h in f["gross_hints"]) + "."}
                 if f["gross_hints"] else {**base, "answer": "no", "checked_span": span, "explanation": "MOCK: нарушений не найдено."})
        elif c.get("na_allowed"):
            r = {**base, "na": True, "na_reason": "MOCK: условие N/A (заглушка до подключения модели)."}
        else:
            r = {**base, **pas(c, True), "evidence_ids": [ops[-1]["i"]], "explanation": "MOCK: оценка-заглушка, подключите LLM_API_KEYS или LLM_API_KEY."}
        results.append(r)
    return {"results": results, "problems": []}
