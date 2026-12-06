"""Run an end-to-end smoke test against a running CQA API server."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

import httpx


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "http://localhost:8000"
CONVERSATION_CHANNEL = "agent chat"


class SmokeTestError(Exception):
    """A smoke-test step failed."""


def load_dotenv_values(path: Path) -> dict[str, str]:
    values = {}
    if not path.is_file():
        return values

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def get_setting(name: str, dotenv_values: dict[str, str], default: str = "") -> str:
    if name in os.environ:
        return os.environ[name]
    return dotenv_values.get(name, default)


def response_body(response: httpx.Response) -> str:
    return response.text.strip() or "<empty response body>"


def request(client: httpx.Client, step: str, method: str, path: str, **kwargs) -> httpx.Response:
    try:
        response = client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        raise SmokeTestError(f"{step} failed: HTTP request error: {exc}") from exc

    if response.status_code >= 400:
        raise SmokeTestError(
            f"{step} failed: HTTP {response.status_code}\n"
            f"Server response: {response_body(response)}"
        )
    return response


def response_json(response: httpx.Response, step: str):
    try:
        return response.json()
    except ValueError as exc:
        raise SmokeTestError(
            f"{step} failed: server returned invalid JSON "
            f"(HTTP {response.status_code}): {response_body(response)}"
        ) from exc


def ensure_success_status(response: httpx.Response, step: str, expected: int) -> None:
    if response.status_code != expected:
        raise SmokeTestError(
            f"{step} failed: expected HTTP {expected}, got HTTP {response.status_code}\n"
            f"Server response: {response_body(response)}"
        )


def create_test_checklist(client: httpx.Client) -> dict:
    identifier = f"smoke_{uuid4().hex[:12]}"
    body = {
        "id": identifier,
        "name": "Smoke test checklist",
        "channels": [CONVERSATION_CHANNEL],
        "checklist": {
            "name": "Smoke test checklist",
            "max_score": 100,
            "criteria": [
                {
                    "id": "politeness",
                    "text": "The agent was polite",
                    "weight": 50,
                    "type": "binary",
                    "na_allowed": False,
                    "critical": False,
                },
                {
                    "id": "issue_resolution",
                    "text": "The agent addressed the customer's question",
                    "weight": 50,
                    "type": "binary",
                    "na_allowed": False,
                    "critical": False,
                },
            ],
        },
    }
    response = request(client, "Create test checklist", "POST", "/api/checklists", json=body)
    result = response_json(response, "Create test checklist")
    checklist_id = result.get("id")
    if not checklist_id:
        raise SmokeTestError(f"Create test checklist failed: missing checklist id in response: {result!r}")

    response = request(
        client,
        "Activate test checklist",
        "POST",
        f"/api/checklists/{checklist_id}/activate",
        json={"version": 1, "channels": [CONVERSATION_CHANNEL]},
    )
    response_json(response, "Activate test checklist")
    return {
        "id": checklist_id,
        "active_checklist": {**body["checklist"], "id": checklist_id},
    }


def active_checklist_for_channel(checklists: list, channel: str):
    for checklist in checklists:
        active = checklist.get("active_checklist")
        if channel in checklist.get("channels", []) and isinstance(active, dict):
            return checklist
    return None


def print_evaluation(evaluation: dict, title: str) -> None:
    print(f"\n{title}")
    totals = evaluation.get("totals") or {}
    print(f"  Итоговый балл: {totals.get('total', 'н/д')}", flush=True)
    criteria = {
        item.get("id"): item.get("text", item.get("id", "Критерий"))
        for item in (evaluation.get("checklist") or {}).get("criteria", [])
    }
    for result in evaluation.get("results", []):
        criterion_id = result.get("criterion_id", "unknown")
        label = criteria.get(criterion_id, criterion_id)
        if result.get("na"):
            score = "N/A"
        elif "score" in result:
            score = str(result["score"])
        else:
            score = str(result.get("answer", "оценка отсутствует"))
        print(f"  {label}: {score}", flush=True)
        explanation = result.get("explanation")
        if explanation:
            print(f"    Объяснение: {explanation}", flush=True)


def run_smoke_test(base_url: str, token: str) -> None:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    prefix = uuid4().hex[:12]
    group_id = f"smoke_{prefix}"
    conversations = [
        {
            "conversation_id": f"smoke-{prefix}-001",
            "channel": CONVERSATION_CHANNEL,
            "language": "ru",
            "transcript": [
                {"timestamp": "2026-01-01T10:00:00Z", "speaker": "client", "text": "Здравствуйте, подскажите, как посмотреть баланс карты?"},
                {"timestamp": "2026-01-01T10:00:20Z", "speaker": "operator", "text": "Здравствуйте! Баланс доступен в приложении в разделе «Карты»."},
                {"timestamp": "2026-01-01T10:00:40Z", "speaker": "client", "text": "Спасибо, нашёл."},
                {"timestamp": "2026-01-01T10:01:00Z", "speaker": "operator", "text": "Рад помочь! Хорошего дня."},
            ],
        },
        {
            "conversation_id": f"smoke-{prefix}-002",
            "channel": CONVERSATION_CHANNEL,
            "language": "ru",
            "transcript": [
                {"timestamp": "2026-01-01T11:00:00Z", "speaker": "client", "text": "Как заблокировать потерянную карту?"},
                {"timestamp": "2026-01-01T11:00:20Z", "speaker": "operator", "text": "Понимаю ваше беспокойство. Откройте приложение, выберите карту и нажмите «Заблокировать»."},
                {"timestamp": "2026-01-01T11:00:40Z", "speaker": "client", "text": "Спасибо, сделаю сейчас."},
                {"timestamp": "2026-01-01T11:01:00Z", "speaker": "operator", "text": "Пожалуйста. Если нужна будет помощь, напишите нам."},
            ],
        },
    ]

    with httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=65.0, follow_redirects=True) as client:
        print("Шаг 1/6: проверка сервера...", flush=True)
        response = request(client, "Health check", "GET", "/health")
        ensure_success_status(response, "Health check", 200)
        print("  Сервер доступен (HTTP 200).", flush=True)

        print("Шаг 2/6: проверка активного чек-листа...", flush=True)
        response = request(client, "List checklists", "GET", "/api/checklists")
        checklists = response_json(response, "List checklists")
        if not isinstance(checklists, list):
            raise SmokeTestError(f"List checklists failed: expected a JSON array, got {checklists!r}")
        checklist = active_checklist_for_channel(checklists, CONVERSATION_CHANNEL)
        if checklist is None:
            checklist = create_test_checklist(client)
            print(f"  Создан и активирован тестовый чек-лист {checklist['id']}.", flush=True)
        else:
            print(f"  Используется активный чек-лист {checklist.get('id')}.", flush=True)

        print("Шаг 3/6: загрузка тестовых диалогов...", flush=True)
        content = json.dumps(conversations, ensure_ascii=False).encode("utf-8")
        response = request(
            client,
            "Upload conversations",
            "POST",
            "/api/conversations/upload",
            params={"group_id": group_id},
            files={"file": ("smoke_test.json", content, "application/json")},
        )
        upload = response_json(response, "Upload conversations")
        conversation_ids = upload.get("conversation_ids")
        if not isinstance(conversation_ids, list) or len(conversation_ids) != 2:
            raise SmokeTestError(f"Upload conversations failed: expected two conversation ids, got {upload!r}")
        print(f"  Загружены: {', '.join(conversation_ids)}", flush=True)

        print("Шаг 4/6: одиночная оценка первого диалога...", flush=True)
        response = request(
            client,
            "Evaluate first conversation",
            "POST",
            "/api/evaluate",
            json={"conversation_id": conversation_ids[0]},
        )
        evaluation = response_json(response, "Evaluate first conversation")
        print_evaluation(evaluation, "Результат одиночной оценки:")

        print("Шаг 5/6: пакетная оценка...", flush=True)
        response = request(
            client,
            "Start batch evaluation",
            "POST",
            "/api/evaluate-batch",
            json={"group_id": group_id, "only_missing": False},
        )
        ensure_success_status(response, "Start batch evaluation", 202)
        batch = response_json(response, "Start batch evaluation")
        batch_id = batch.get("batch_id")
        if not batch_id:
            raise SmokeTestError(f"Start batch evaluation failed: missing batch_id in response: {batch!r}")

        deadline = time.monotonic() + 60
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SmokeTestError(f"Batch polling timed out after 60 seconds (batch_id={batch_id}).")
            time.sleep(min(2, remaining))
            response = request(
                client,
                "Poll batch status",
                "GET",
                f"/api/batches/{batch_id}",
                timeout=max(0.1, min(10, deadline - time.monotonic())),
            )
            batch = response_json(response, "Poll batch status")
            status = batch.get("status")
            processed = batch.get("processed", 0)
            total = batch.get("total", 0)
            failed_count = batch.get("failed_count", 0)
            print(f"  Batch {batch_id}: {status}, обработано {processed}/{total}, ошибок {failed_count}.", flush=True)
            if status in ("completed", "failed"):
                break

        if batch.get("status") != "completed" or batch.get("failed_count", 0):
            raise SmokeTestError(f"Batch evaluation failed: {json.dumps(batch, ensure_ascii=False)}")

        print("Шаг 6/6: итог второго диалога...", flush=True)
        response = request(
            client,
            "Get second conversation",
            "GET",
            f"/api/conversations/{conversation_ids[1]}",
        )
        card = response_json(response, "Get second conversation")
        final_evaluation = card.get("evaluation")
        if not isinstance(final_evaluation, dict):
            raise SmokeTestError(f"Second conversation was not evaluated: {card!r}")
        print(f"  Статус: evaluated; conversation_id={conversation_ids[1]}", flush=True)
        print_evaluation(final_evaluation, "Итоговая оценка второго диалога:")


def main() -> int:
    dotenv_values = load_dotenv_values(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run an HTTP end-to-end smoke test against the CQA API.")
    parser.add_argument(
        "--base-url",
        default=get_setting("BASE_URL", dotenv_values, DEFAULT_BASE_URL),
        help="API base URL (default: BASE_URL environment/.env value or http://localhost:8000)",
    )
    args = parser.parse_args()
    token = get_setting("API_AUTH_TOKEN", dotenv_values)

    try:
        run_smoke_test(args.base_url, token)
    except SmokeTestError as exc:
        print(f"Smoke test failed: {exc}", file=sys.stderr)
        return 1

    print("\nSmoke test passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
