import csv
import io
import json
import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

MAX_UPLOAD_CONVERSATIONS = 5
MAX_EVALUATION_RUNS = 3


def _configured_value(name: str, default: str = "") -> str:
    try:
        secret = st.secrets.get(name)
    except (FileNotFoundError, KeyError):
        secret = None
    return str(secret or os.getenv(name) or default)


def _count_uploaded_conversations(filename: str, content: bytes) -> int | None:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None

    if filename.lower().endswith(".json"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(data, dict):
            if isinstance(data.get("records"), list):
                data = data["records"]
            elif isinstance(data.get("conversations"), list):
                data = data["conversations"]
        return len(data) if isinstance(data, list) else None

    if filename.lower().endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            return None
        id_field = next(
            (field for field in reader.fieldnames if field and field.strip() == "conversation_id"),
            None,
        )
        if id_field is None:
            return None
        conversation_ids = {
            value.strip()
            for row in reader
            if (value := (row.get(id_field) or "").strip())
        }
        return len(conversation_ids)

    return None


class APIClient:
    def __init__(self, base_url: str, token: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def request(
        self, method: str, path: str, timeout: float = 30, **kwargs: Any
    ) -> tuple[Any | None, str | None]:
        try:
            response = httpx.request(
                method,
                f"{self.base_url}{path}",
                headers=self.headers,
                timeout=timeout,
                **kwargs,
            )
        except httpx.TimeoutException:
            return None, "Истекло время ожидания ответа API."
        except httpx.RequestError:
            return None, "Не удалось связаться с API. Проверьте URL и доступность сервера."

        try:
            payload = response.json()
        except ValueError:
            payload = {}

        if not response.is_success:
            messages = {
                401: "401: неверный или отсутствующий API Auth Token.",
                404: "404: запрошенный ресурс не найден.",
                422: "422: API отклонил данные запроса.",
                500: "500: внутренняя ошибка API.",
                503: "503: API временно недоступен.",
            }
            detail = payload.get("detail") or payload.get("error") if isinstance(payload, dict) else None
            message = messages.get(response.status_code, f"HTTP {response.status_code}.")
            if detail:
                message = f"{message} {detail}"
            return None, message
        return payload, None


def _show_error(error: str | None) -> bool:
    if error:
        st.error(error)
        return True
    return False


def _load_conversations(api: APIClient) -> list[dict[str, Any]] | None:
    payload, error = api.request("GET", "/api/conversations")
    if _show_error(error):
        return None
    if not isinstance(payload, list):
        st.error("API вернул неожиданный формат списка диалогов.")
        return None
    return payload


def _upload_and_evaluate(api: APIClient) -> None:
    st.subheader("Загрузка датасета")
    with st.form("upload_form"):
        uploaded_file = st.file_uploader("Файл диалогов (.json или .csv)", type=["json", "csv"])
        group_id = st.text_input("Group ID (необязательно)", key="upload_group_input")
        upload_clicked = st.form_submit_button("Загрузить")

    if upload_clicked:
        if uploaded_file is None:
            st.error("Выберите файл .json или .csv.")
        else:
            file_content = uploaded_file.getvalue()
            conversation_count = _count_uploaded_conversations(uploaded_file.name, file_content)
            if conversation_count is not None and conversation_count > MAX_UPLOAD_CONVERSATIONS:
                st.warning("В демо-режиме можно загрузить не более 5 диалогов за один раз.")
            else:
                params = {"group_id": group_id.strip()} if group_id.strip() else {}
                payload, error = api.request(
                    "POST",
                    "/api/conversations/upload",
                    params=params,
                    files={
                        "file": (
                            uploaded_file.name,
                            file_content,
                            uploaded_file.type or "application/octet-stream",
                        )
                    },
                )
                if not _show_error(error):
                    if isinstance(payload, dict):
                        st.session_state["uploaded_group_id"] = payload.get("group_id", "")
                        st.session_state["uploaded_conversation_ids"] = payload.get("conversation_ids") or []
                        st.success(
                            f"Загружено диалогов: {payload.get('loaded', 0)}. "
                            f"Группа: {payload.get('group_id', '—')}."
                        )
                    else:
                        st.error("API вернул неожиданный ответ на загрузку.")

    group_for_evaluation = st.session_state.get("uploaded_group_id", "")
    if group_for_evaluation:
        evaluation_runs = st.session_state.get("evaluation_runs", 0)
        st.info(f"Последняя загруженная группа: **{group_for_evaluation}**")
        st.caption(f"Запусков оценки в этой сессии: {evaluation_runs}/{MAX_EVALUATION_RUNS}")
        if evaluation_runs >= MAX_EVALUATION_RUNS:
            st.warning("Достигнут лимит: в демо-режиме доступно не более 3 запусков оценки за сессию.")
        if st.button(
            "Запустить оценку диалогов",
            key="start_batch",
            disabled=evaluation_runs >= MAX_EVALUATION_RUNS,
        ):
            conversation_ids = list(st.session_state.get("uploaded_conversation_ids") or [])
            if not conversation_ids:
                group_payload, list_error = api.request(
                    "GET", "/api/conversations", params={"group": group_for_evaluation}
                )
                if _show_error(list_error):
                    return
                if not isinstance(group_payload, list):
                    st.error("API вернул неожиданный формат списка диалогов.")
                    return
                conversation_ids = [
                    str(item["conversation_id"])
                    for item in group_payload
                    if isinstance(item, dict) and item.get("conversation_id")
                ]

            if not conversation_ids:
                st.info("В выбранной группе нет диалогов для оценки.")
                return

            st.session_state["evaluation_runs"] = evaluation_runs + 1
            if st.session_state["evaluation_runs"] >= MAX_EVALUATION_RUNS:
                st.warning("Достигнут лимит: в демо-режиме доступно не более 3 запусков оценки за сессию.")

            total = len(conversation_ids)
            progress_bar = st.progress(0, text=f"Запуск оценки: 0/{total}")
            status_area = st.empty()
            errors: list[dict[str, str]] = []
            succeeded = 0

            for index, cid in enumerate(conversation_ids, start=1):
                progress_bar.progress(
                    (index - 1) / total,
                    text=f"Оценка {index}/{total}: {cid}",
                )
                _, eval_error = api.request(
                    "POST",
                    "/api/evaluate",
                    json={"conversation_id": cid},
                    timeout=90,
                )
                if eval_error:
                    errors.append({"conversation_id": cid, "error": eval_error})
                else:
                    succeeded += 1
                progress_bar.progress(
                    index / total,
                    text=f"Обработано {index}/{total}",
                )

            if not errors:
                status_area.success(f"Оценка завершена: успешно {succeeded} из {total}.")
            elif succeeded == 0:
                status_area.error(f"Не удалось оценить ни один диалог (ошибок: {len(errors)}).")
            else:
                status_area.warning(
                    f"Оценка завершена частично: успешно {succeeded} из {total}, ошибок: {len(errors)}."
                )
            if errors:
                st.dataframe(pd.DataFrame(errors), use_container_width=True, hide_index=True)


def _conversation_browser(api: APIClient) -> None:
    st.subheader("Диалоги")
    conversations = _load_conversations(api)
    if conversations is None:
        return
    if not conversations:
        st.info("Диалогов пока нет.")
        return

    frame = pd.DataFrame(conversations)
    for column in ("conversation_id", "group_id", "channel", "total", "preview"):
        if column not in frame.columns:
            frame[column] = None
    first, second, third = st.columns(3)
    group_options = ["Все"] + sorted(frame["group_id"].dropna().astype(str).unique().tolist())
    channel_options = ["Все"] + sorted(frame["channel"].dropna().astype(str).unique().tolist())
    selected_group = first.selectbox("Группа", group_options)
    selected_channel = second.selectbox("Канал", channel_options)
    evaluation_filter = third.selectbox("Оценка", ["Любая", "Оценена", "Не оценена"])

    search = st.text_input("Поиск по ID или превью")
    filtered = frame.copy()
    if selected_group != "Все":
        filtered = filtered[filtered["group_id"].astype(str) == selected_group]
    if selected_channel != "Все":
        filtered = filtered[filtered["channel"].astype(str) == selected_channel]
    if evaluation_filter == "Оценена":
        filtered = filtered[filtered["total"].notna()]
    elif evaluation_filter == "Не оценена":
        filtered = filtered[filtered["total"].isna()]
    if search:
        searchable = filtered["conversation_id"].astype(str) + " " + filtered["preview"].fillna("").astype(str)
        filtered = filtered[searchable.str.contains(search, case=False, regex=False)]

    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Скачать отчёт в CSV",
        data=filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="conversations_report.csv",
        mime="text/csv",
    )
    if filtered.empty:
        st.info("По выбранным фильтрам диалоги не найдены.")
        return

    conversation_id = st.selectbox(
        "Выберите conversation_id",
        filtered["conversation_id"].astype(str).tolist(),
    )
    payload, error = api.request("GET", f"/api/conversations/{conversation_id}")
    if _show_error(error):
        return
    if not isinstance(payload, dict):
        st.error("API вернул неожиданный формат карточки диалога.")
        return

    conversation = payload.get("conversation") or {}
    evaluation = payload.get("evaluation")
    if not evaluation:
        st.info("Для этого диалога ещё нет оценки.")
        transcript = conversation.get("transcript") or []
        _show_transcript(transcript)
        return

    totals = evaluation.get("totals") or {}
    metric_columns = st.columns(4)
    metric_columns[0].metric("Итоговый балл", totals.get("total", "—"))
    metric_columns[1].metric("Версия чек-листа", evaluation.get("checklist_version", "—"))
    metric_columns[2].metric("Модель", evaluation.get("model", "—"))
    metric_columns[3].metric("Время оценки (мс)", evaluation.get("ms", "—"))
    original_total = (evaluation.get("original_totals") or {}).get("total")
    if original_total is not None and original_total != totals.get("total"):
        st.caption(f"Исходный балл до решений по апелляциям: {original_total}")

    st.markdown("#### Переписка")
    _show_transcript(conversation.get("transcript") or [])
    _show_criteria(api, evaluation)


def _show_transcript(transcript: list[dict[str, Any]]) -> None:
    labels = {"client": "Клиент", "operator": "Оператор"}
    lines = [
        f"[{index}] {labels.get(str(turn.get('speaker', '')).lower(), turn.get('speaker', ''))}: "
        f"{turn.get('text', '')}"
        for index, turn in enumerate(transcript)
    ]
    st.text_area("Реплики (номера используются в evidence_ids)", "\n".join(lines), height=300)


def _show_criteria(api: APIClient, evaluation: dict[str, Any]) -> None:
    checklist = evaluation.get("checklist") or {}
    criteria = checklist.get("criteria") or []
    results = evaluation.get("final_results") or evaluation.get("results") or []
    by_id = {result.get("criterion_id"): result for result in results}
    st.markdown("#### Разбор критериев")
    appeals = evaluation.get("appeals") or []
    if appeals:
        with st.expander("Апелляции по этой оценке"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "criterion_id": appeal.get("criterion_id"),
                            "status": appeal.get("status"),
                            "author": appeal.get("author"),
                            "comment": appeal.get("comment"),
                        }
                        for appeal in appeals
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    appeal_options = []
    for criterion in criteria:
        criterion_id = criterion.get("id")
        result = by_id.get(criterion_id, {})
        if result.get("na"):
            status = f"N/A — {result.get('na_reason', '')}"
            failed = False
        elif criterion.get("type") == "scale":
            score = result.get("score", "—")
            status = f"{score} / {criterion.get('scale', {}).get('max', '—')}"
            failed = isinstance(score, (int, float)) and score < criterion.get("scale", {}).get("max", score)
        else:
            answer = result.get("answer", "—")
            status = answer
            failed = (
                answer == "yes"
                if criterion.get("critical_on") == "yes"
                else answer == "no"
            )
        if result.get("overridden"):
            status += " (апелляция)"
        with st.expander(f"{criterion.get('text', criterion_id)} — {status}"):
            st.write(f"**Статус:** {status}")
            st.write(f"**Объяснение:** {result.get('explanation') or '—'}")
            evidence_ids = result.get("evidence_ids") or []
            st.write(f"**evidence_ids:** {', '.join(map(str, evidence_ids)) if evidence_ids else '—'}")
            if result.get("checked_span"):
                st.write(f"**Проверенный диапазон:** {result['checked_span']}")
            if failed and result.get("suggestion"):
                st.info(f"Предложение: {result['suggestion']}")
        if criterion_id:
            appeal_options.append((f"{criterion_id} — {criterion.get('text', '')}", criterion_id))

    if not appeal_options:
        return
    st.markdown("#### Подать апелляцию")
    with st.form("appeal_form"):
        selected_label = st.selectbox("Критерий", [label for label, _ in appeal_options])
        comment = st.text_area("Обоснование апелляции")
        author = st.text_input("Автор", value="Оператор")
        submit = st.form_submit_button("Отправить апелляцию")
    if submit:
        criterion_id = dict(appeal_options)[selected_label]
        payload, error = api.request(
            "POST",
            "/api/appeals",
            json={
                "evaluation_id": evaluation.get("id"),
                "criterion_id": criterion_id,
                "comment": comment,
                "author": author,
            },
        )
        if not _show_error(error):
            st.success(f"Апелляция создана: {payload.get('id', '')}")


def _appeals_and_checklists(api: APIClient) -> None:
    st.subheader("Апелляции")
    status_filter = st.selectbox("Статус апелляций", ["Все", "open", "upheld", "changed"])
    params = {"status": status_filter} if status_filter != "Все" else None
    appeals, error = api.request("GET", "/api/appeals", params=params)
    if not _show_error(error):
        if not isinstance(appeals, list):
            st.error("API вернул неожиданный формат списка апелляций.")
        elif not appeals:
            st.info("Апелляций нет.")
        else:
            for appeal in appeals:
                title = (
                    f"{appeal.get('conversation_id', '—')} · {appeal.get('criterion_id', '—')} "
                    f"· {appeal.get('status', '—')}"
                )
                with st.expander(title):
                    st.write(f"**Автор:** {appeal.get('author', '—')}")
                    st.write(f"**Комментарий:** {appeal.get('comment', '—')}")
                    st.json(appeal.get("original", {}))
                    if appeal.get("status") == "open":
                        _appeal_decision_form(api, appeal)

    st.subheader("Активные чек-листы")
    checklists, checklist_error = api.request("GET", "/api/checklists")
    if _show_error(checklist_error):
        return
    if not isinstance(checklists, list):
        st.error("API вернул неожиданный формат списка чек-листов.")
        return
    active_checklists = [
        item for item in checklists
        if item.get("active_checklist") and item.get("active") is not None
    ]
    if not active_checklists:
        st.info("Активных чек-листов нет.")
    for item in active_checklists:
        with st.expander(
            f"{item.get('name', item.get('id'))} · v{item.get('active')} · "
            f"каналы: {', '.join(item.get('channels') or []) or 'не назначены'}"
        ):
            st.dataframe(
                pd.DataFrame(item["active_checklist"].get("criteria") or []),
                use_container_width=True,
                hide_index=True,
            )


def _appeal_decision_form(api: APIClient, appeal: dict[str, Any]) -> None:
    action = st.selectbox("Решение", ["uphold", "change"], key=f"action_{appeal.get('id')}")
    with st.form(f"decision_{appeal.get('id')}"):
        reason = st.text_area("Причина решения", key=f"reason_{appeal.get('id')}")
        original = appeal.get("original") or {}
        decision_data: dict[str, Any] = {}
        if action == "change":
            not_applicable = st.checkbox("Изменить на N/A", key=f"na_{appeal.get('id')}")
            decision_data["na"] = not_applicable
            if not not_applicable:
                if "score" in original:
                    decision_data["score"] = st.number_input(
                        "Новый балл", value=float(original["score"]), key=f"score_{appeal.get('id')}"
                    )
                else:
                    decision_data["answer"] = st.selectbox(
                        "Новый ответ", ["yes", "no"], key=f"answer_{appeal.get('id')}"
                    )
        reviewer = st.text_input("Проверяющий", value="Проверяющий", key=f"reviewer_{appeal.get('id')}")
        submit = st.form_submit_button("Принять решение")
    if submit:
        payload, error = api.request(
            "POST",
            f"/api/appeals/{appeal.get('id')}/decide",
            json={"action": action, "reason": reason, "reviewer": reviewer, **decision_data},
        )
        if not _show_error(error):
            st.success(f"Апелляция обработана: {payload.get('appeal', {}).get('status', 'готово')}")


def main() -> None:
    st.set_page_config(page_title="CQA — контроль качества", layout="wide")
    st.title("Контроль качества диалогов")
    st.session_state.setdefault("evaluation_runs", 0)

    with st.sidebar:
        st.header("Подключение к API")
        base_url = _configured_value("API_BASE_URL", "http://localhost:8000")
        token = _configured_value("API_AUTH_TOKEN")
        api = APIClient(base_url, token)
        st.caption("Активен публичный демо-режим. Настройки подключения скрыты.")
        if st.button("Проверить API"):
            health, error = api.request("GET", "/health")
            if _show_error(error):
                st.session_state["api_health"] = False
            elif isinstance(health, dict) and health.get("status") == "ok":
                st.session_state["api_health"] = True
            else:
                st.session_state["api_health"] = False
                st.error("API ответил неожиданным результатом проверки связи.")

        health_state = st.session_state.get("api_health")
        if health_state is True:
            st.success("API доступен")
        elif health_state is False:
            st.error("API недоступен")
        else:
            st.caption("Связь ещё не проверена.")

    upload_tab, conversation_tab, appeals_tab = st.tabs(
        ["Загрузка и оценка", "Диалоги и разбор оценок", "Апелляции и чек-листы"]
    )
    with upload_tab:
        _upload_and_evaluate(api)
    with conversation_tab:
        _conversation_browser(api)
    with appeals_tab:
        _appeals_and_checklists(api)


if __name__ == "__main__":
    main()
