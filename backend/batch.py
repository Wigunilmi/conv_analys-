"""Background batch evaluation via Redis (arq) with pinned checklist snapshots."""

import asyncio
from datetime import datetime, timezone
import json
import os
from uuid import uuid4

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .database import connect
from .evaluations import run_evaluation


router = APIRouter()


class BatchRequest(BaseModel):
    group_id: str | None = None
    only_missing: bool = False
    concurrency: int | None = Field(default=None, ge=1)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def batch_snapshot(path, group_id, only_missing):
    with connect(path) as connection, connection:
        connection.execute("BEGIN")
        # Evaluations and criteria commit together, so a persisted evaluation is completed.
        completed = {(row["conversation_id"], row["checklist_id"], row["checklist_version"])
                     for row in connection.execute("SELECT conversation_id, checklist_id, checklist_version FROM evaluations")} if only_missing else set()
        rows = connection.execute("""SELECT c.id, c.payload, s.id AS checklist_id, s.name, v.version, v.checklist
            FROM conversations c
            LEFT JOIN channel_checklists cc ON cc.channel = c.channel
            LEFT JOIN checklists s ON s.id = cc.checklist_id
            LEFT JOIN checklist_versions v ON v.checklist_id = cc.checklist_id AND v.version = cc.active_version
            ORDER BY c.rowid""").fetchall()
        jobs = []
        for row in rows:
            conversation = json.loads(row["payload"])
            if group_id and conversation.get("group_id") != group_id:
                continue
            if (row["id"], row["checklist_id"], row["version"]) in completed:
                continue
            context = None if row["checklist"] is None else {
                "conversation": conversation, "checklist_id": row["checklist_id"], "checklist_name": row["name"],
                "checklist_version": row["version"], "checklist": json.loads(row["checklist"]),
            }
            jobs.append((row["id"], context))
    return jobs


def create_batch_job(path, total: int) -> dict:
    batch_id = "batch_" + uuid4().hex
    created_at = _now_iso()
    with connect(path) as connection, connection:
        connection.execute(
            """INSERT INTO batch_jobs (id, status, total, processed, failed_count, created_at, errors)
               VALUES (?, 'pending', ?, 0, 0, ?, '[]')""",
            (batch_id, total, created_at),
        )
    return {"batch_id": batch_id, "status": "pending", "total": total, "created_at": created_at}


def get_batch_job(path, batch_id: str) -> dict | None:
    with connect(path) as connection:
        row = connection.execute("SELECT * FROM batch_jobs WHERE id = ?", (batch_id,)).fetchone()
    if row is None:
        return None
    return {
        "batch_id": row["id"],
        "status": row["status"],
        "total": row["total"],
        "processed": row["processed"],
        "failed_count": row["failed_count"],
        "created_at": row["created_at"],
        "finished_at": row["finished_at"],
        "error": row["error"],
        "errors": json.loads(row["errors"] or "[]"),
    }


def mark_batch_running(path, batch_id: str) -> None:
    with connect(path) as connection, connection:
        connection.execute("UPDATE batch_jobs SET status = 'running' WHERE id = ?", (batch_id,))


def record_batch_item(path, batch_id: str, ok: bool, cid: str, error: str | None = None) -> None:
    with connect(path) as connection, connection:
        if ok:
            connection.execute("UPDATE batch_jobs SET processed = processed + 1 WHERE id = ?", (batch_id,))
        else:
            row = connection.execute("SELECT errors FROM batch_jobs WHERE id = ?", (batch_id,)).fetchone()
            errors = json.loads((row["errors"] if row else None) or "[]")
            errors.append({"cid": cid, "error": error or "unknown error"})
            connection.execute(
                """UPDATE batch_jobs
                   SET processed = processed + 1, failed_count = failed_count + 1, errors = ?
                   WHERE id = ?""",
                (json.dumps(errors, ensure_ascii=False), batch_id),
            )


def finish_batch_job(path, batch_id: str, status: str, error: str | None = None) -> None:
    with connect(path) as connection, connection:
        connection.execute(
            "UPDATE batch_jobs SET status = ?, finished_at = ?, error = ? WHERE id = ?",
            (status, _now_iso(), error, batch_id),
        )


async def process_batch(path, batch_id: str, jobs: list, concurrency: int) -> None:
    await run_in_threadpool(mark_batch_running, path, batch_id)
    if not jobs:
        await run_in_threadpool(finish_batch_job, path, batch_id, "completed")
        return

    semaphore = asyncio.Semaphore(max(1, concurrency))
    progress_lock = asyncio.Lock()

    async def process_one(cid, context):
        async with semaphore:
            try:
                if context is None:
                    raise RuntimeError("No active checklist for conversation channel")
                await run_evaluation(path, context)
                async with progress_lock:
                    await run_in_threadpool(record_batch_item, path, batch_id, True, cid)
            except Exception as exc:
                async with progress_lock:
                    await run_in_threadpool(record_batch_item, path, batch_id, False, cid, str(exc))

    try:
        await asyncio.gather(*(process_one(cid, context) for cid, context in jobs))
        await run_in_threadpool(finish_batch_job, path, batch_id, "completed")
    except Exception as exc:
        await run_in_threadpool(finish_batch_job, path, batch_id, "failed", str(exc))
        raise


async def _get_redis_pool(request: Request):
    pool = getattr(request.app.state, "redis_pool", None)
    if pool is None:
        redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        pool = await create_pool(RedisSettings.from_dsn(redis_url))
        request.app.state.redis_pool = pool
    return pool


@router.post("/api/evaluate-batch", status_code=202, summary="Enqueue batch evaluation")
async def evaluate_batch(body: BatchRequest, request: Request):
    try:
        concurrency = body.concurrency if body.concurrency is not None else int(os.environ.get("LLM_CONCURRENCY", "4"))
        if concurrency < 1:
            raise ValueError
    except ValueError:
        return JSONResponse(status_code=400, content={"error": "LLM_CONCURRENCY must be a positive integer"})

    path = request.app.state.database_path
    jobs = await run_in_threadpool(batch_snapshot, path, body.group_id, body.only_missing)
    job = await run_in_threadpool(create_batch_job, path, len(jobs))
    try:
        pool = await _get_redis_pool(request)
        await pool.enqueue_job("run_batch_job", job["batch_id"], jobs, concurrency)
    except Exception as exc:
        await run_in_threadpool(finish_batch_job, path, job["batch_id"], "failed", str(exc))
        return JSONResponse(status_code=503, content={"error": "Failed to enqueue batch job"})

    return JSONResponse(
        status_code=202,
        content={"batch_id": job["batch_id"], "status": job["status"], "total": job["total"]},
    )


@router.get("/api/batches/{batch_id}", summary="Get batch job status")
async def batch_status(batch_id: str, request: Request):
    job = await run_in_threadpool(get_batch_job, request.app.state.database_path, batch_id)
    if job is None:
        return JSONResponse(status_code=404, content={"error": f"batch {batch_id} not found"})
    return job
