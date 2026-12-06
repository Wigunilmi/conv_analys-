"""ARQ Redis worker for background batch evaluation jobs."""

import os
from typing import ClassVar

from arq.connections import RedisSettings
from starlette.concurrency import run_in_threadpool

from .batch import process_batch
from .database import database_path, migrate
from .migrate_postgres import check_postgres_schema
from .postgres import is_postgres


async def startup(ctx):
    path = database_path()
    await run_in_threadpool(check_postgres_schema if is_postgres(path) else migrate, path)
    ctx["database_path"] = path


async def run_batch_job(ctx, batch_id: str, jobs: list, concurrency: int):
    path = ctx.get("database_path") or database_path()
    await process_batch(path, batch_id, jobs, concurrency)


class WorkerSettings:
    functions: ClassVar[list] = [run_batch_job]
    on_startup = startup
    redis_settings = RedisSettings.from_dsn(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
