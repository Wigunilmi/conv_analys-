"""Conversation list, upload, and cards built solely from persisted data."""

import csv
import io
import json
from uuid import uuid4

from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from .cqa.pii import mask_conversation_pii
from .database import connect
from .evaluations import evaluation_view
from .groups import save_group


router = APIRouter()


class TranscriptTurn(BaseModel):
    timestamp: str | None = None
    speaker: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class ConversationUploadItem(BaseModel):
    conversation_id: str = Field(..., min_length=1)
    channel: str = Field(..., min_length=1)
    language: str | None = None
    transcript: list[TranscriptTurn] = Field(..., min_length=1)
    audio_url: str | None = None


class DatasetParseError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _format_validation_error(record_num: int, exc: ValidationError) -> str:
    err = exc.errors()[0]
    loc = ".".join(str(part) for part in err.get("loc", ()))
    return f"Record #{record_num} ({loc}): {err.get('msg')}"


def _parse_json_dataset(raw_text: str) -> list[dict]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DatasetParseError(400, f"Invalid JSON: {exc.msg} at line {exc.lineno}") from None
    if isinstance(data, dict):
        if isinstance(data.get("records"), list):
            data = data["records"]
        elif isinstance(data.get("conversations"), list):
            data = data["conversations"]
        else:
            raise DatasetParseError(400, "JSON root must be an array or an object with 'records' list")
    if not isinstance(data, list) or not data:
        raise DatasetParseError(400, "Dataset must be a non-empty list of conversations")
    records = []
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise DatasetParseError(422, f"Record #{idx}: expected JSON object")
        try:
            validated = ConversationUploadItem.model_validate(item)
        except ValidationError as exc:
            raise DatasetParseError(422, _format_validation_error(idx, exc)) from None
        records.append(validated.model_dump())
    return records


def _parse_csv_dataset(raw_text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(raw_text))
    if not reader.fieldnames:
        raise DatasetParseError(400, "CSV file is empty or missing header")
    fields = {name.strip() for name in reader.fieldnames if name}
    if not {"conversation_id", "channel"}.issubset(fields):
        raise DatasetParseError(400, "Missing required CSV columns: conversation_id, channel")
    has_transcript_col = "transcript" in fields
    has_turn_cols = {"speaker", "text"}.issubset(fields)
    if not has_transcript_col and not has_turn_cols:
        raise DatasetParseError(400, "CSV must include either 'transcript' column or 'speaker' and 'text' columns")

    grouped: dict[str, dict] = {}
    row_numbers: dict[str, int] = {}
    for row_idx, row in enumerate(reader, start=1):
        cid = (row.get("conversation_id") or "").strip()
        channel = (row.get("channel") or "").strip()
        if not cid or not channel:
            raise DatasetParseError(422, f"Row #{row_idx}: conversation_id and channel are required")
        if has_transcript_col:
            try:
                transcript = json.loads(row.get("transcript") or "")
            except json.JSONDecodeError:
                raise DatasetParseError(422, f"Row #{row_idx}: invalid JSON in transcript column") from None
            if cid in grouped:
                raise DatasetParseError(422, f"Row #{row_idx}: duplicate conversation_id '{cid}'")
            grouped[cid] = {
                "conversation_id": cid,
                "channel": channel,
                "language": (row.get("language") or "").strip() or None,
                "audio_url": (row.get("audio_url") or "").strip() or None,
                "transcript": transcript,
            }
            row_numbers[cid] = row_idx
        else:
            entry = grouped.setdefault(
                cid,
                {
                    "conversation_id": cid,
                    "channel": channel,
                    "language": (row.get("language") or "").strip() or None,
                    "audio_url": (row.get("audio_url") or "").strip() or None,
                    "transcript": [],
                },
            )
            row_numbers.setdefault(cid, row_idx)
            entry["transcript"].append({
                "timestamp": (row.get("timestamp") or "").strip() or None,
                "speaker": (row.get("speaker") or "").strip(),
                "text": (row.get("text") or "").strip(),
            })

    if not grouped:
        raise DatasetParseError(400, "CSV dataset contains no rows")

    records = []
    for cid, item in grouped.items():
        try:
            validated = ConversationUploadItem.model_validate(item)
        except ValidationError as exc:
            raise DatasetParseError(422, _format_validation_error(row_numbers[cid], exc)) from None
        records.append(validated.model_dump())
    return records


def parse_upload_dataset(filename: str | None, content: bytes) -> list[dict]:
    name = (filename or "").lower()
    if not name.endswith((".json", ".csv")):
        raise DatasetParseError(400, "Unsupported file format; expected .json or .csv")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DatasetParseError(400, "File must be UTF-8 encoded") from None
    return _parse_json_dataset(text) if name.endswith(".json") else _parse_csv_dataset(text)


def list_conversations(path, group=None):
    with connect(path) as connection, connection:
        connection.execute("BEGIN")  # One consistent read snapshot for rows, results and versions.
        latest = {row["conversation_id"]: row for row in connection.execute(
            """SELECT e.* FROM evaluations e JOIN
               (SELECT conversation_id, MAX(rowid) AS last_row FROM evaluations GROUP BY conversation_id) latest
               ON e.rowid = latest.last_row""")}
        active = {row["channel"]: (row["checklist_id"], row["active_version"])
                  for row in connection.execute("SELECT * FROM channel_checklists")}
        items = []
        for row in connection.execute("SELECT * FROM conversations ORDER BY rowid"):
            conversation = json.loads(row["payload"])
            if group and conversation.get("group_id") != group:
                continue
            evaluation = latest.get(row["id"])
            view = evaluation_view(connection, evaluation) if evaluation is not None else None
            transcript = conversation.get("transcript", [])
            preview = next((line.get("text") or "" for line in transcript if line.get("speaker") == "client"), "")
            items.append({
                "conversation_id": row["id"], "group_id": conversation.get("group_id"),
                "channel": conversation.get("channel"), "language": conversation.get("language"),
                "lines": len(transcript), "total": view["totals"]["total"] if view else None,
                "original_total": view["original_totals"]["total"] if view else None,
                "critical": view["totals"]["critical_errors"] if view else [],
                "checklist_id": view["checklist_id"] if view else None,
                "checklist_version": view["checklist_version"] if view else None,
                "outdated": view is not None and (view["checklist_id"], view["checklist_version"]) != active.get(row["channel"]),
                "low_confidence": len(view["low_confidence"]) if view else 0,
                "appeals_open": sum(appeal["status"] == "open" for appeal in view["appeals"]) if view else 0,
                "appeals_total": len(view["appeals"]) if view else 0,
                "evaluated_at": view["created_at"] if view else None,
                "model": view.get("model") if view else None,
                "cost_usd": view.get("cost_usd") if view else None,
                "ms": view.get("ms") if view else None, "preview": preview[:120],
            })
    return items


def conversation_card(path, conversation_id):
    with connect(path) as connection, connection:
        connection.execute("BEGIN")
        row = connection.execute("SELECT payload FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if row is None:
            return None
        evaluations = connection.execute(
            "SELECT * FROM evaluations WHERE conversation_id = ? ORDER BY rowid", (conversation_id,),
        ).fetchall()
        views = [evaluation_view(connection, evaluation) for evaluation in evaluations]
        history = [{"id": view["id"], "created_at": view["created_at"], "checklist_id": view["checklist_id"],
                    "checklist_version": view["checklist_version"], "model": view.get("model"),
                    "total": view["totals"]["total"]} for view in views]
        conversation = json.loads(row["payload"])
        return {"conversation": conversation, "evaluation": views[-1] if views else None,
                "history": history}


@router.post("/api/conversations/upload", summary="Upload conversations dataset (CSV/JSON)")
async def upload_conversations(
    request: Request,
    file: UploadFile = File(...),
    group_id: str | None = Query(default=None),
):
    content = await file.read()
    try:
        records = parse_upload_dataset(file.filename, content)
    except DatasetParseError as exc:
        return JSONResponse(status_code=exc.status, content={"error": exc.message})
    resolved_group = (group_id or "").strip() or f"upload_{uuid4().hex[:8]}"
    masked_records = [mask_conversation_pii(record) for record in records]
    loaded = await run_in_threadpool(save_group, request.app.state.database_path, resolved_group, masked_records)
    return {
        "loaded": loaded,
        "group_id": resolved_group,
        "conversation_ids": [record["conversation_id"] for record in masked_records],
    }


@router.get("/api/conversations", summary="List conversations")
async def get_conversations(request: Request, group: str | None = None):
    return await run_in_threadpool(list_conversations, request.app.state.database_path, group)


@router.get("/api/conversations/{conversation_id}", summary="Get conversation details and evaluation history")
async def get_conversation(conversation_id: str, request: Request):
    card = await run_in_threadpool(conversation_card, request.app.state.database_path, conversation_id)
    if card is None:
        return JSONResponse(status_code=404, content={"error": "not found"})
    return card
