# Conversation Quality Assessment (CQA) API

Backend-сервис на **FastAPI** для автоматической оценки качества диалогов службы поддержки (чаты и голосовые звонки) с помощью LLM по версионируемым чек-листам и встроенной системой апелляций.

##Demo

backend: https://convanalys-production.up.railway.app/docs
frontend: https://conv-quality-analyser.streamlit.app/

## Основные возможности

- **Оценка диалогов через LLM**: детерминированное извлечение фактов (`backend/cqa/facts.py`) → оценка LLM по критериям чек-листа (`backend/cqa/evaluator.py`) → санитизация и расчёт итоговых баллов (`backend/cqa/scoring.py`). Без API-ключей работает автономный `MOCK`-режим.
- **Пул LLM API-ключей**: `LLM_API_KEYS` принимает ключи через запятую и автоматически переключает ключ при `401` / `402` / `403`; при `429` ключ временно отправляется на cooldown. `LLM_API_KEY` продолжает поддерживаться.
- **Устойчивость к сбоям LLM API**: экспоненциальные ретраи (`tenacity`) на таймауты, сетевые ошибки и коды `429` / `5xx`, ограничение параллелизма (`asyncio.Semaphore` + семафор в клиенте) и изоляция ошибок по каждому диалогу.
- **Асинхронная пакетная обработка**: `POST /api/evaluate-batch` ставит задачу в очередь **Redis (`arq`)** и возвращает `202 Accepted` с `batch_id`, а фоновый воркер сохраняет оценки и обновляет прогресс в БД.
- **Версионируемые чек-листы и апелляции**: изменение чек-листа не пересчитывает исторические оценки; операторы могут подавать апелляции (`open` → `upheld` / `changed`), которые динамически учитываются в `final_results`.
- **Загрузка пользовательских датасетов**: импорт диалогов в форматах **CSV** и **JSON** с Pydantic-валидацией через `POST /api/conversations/upload`.

## Стек технологий

- **Python 3.14** · **FastAPI** · **Pydantic v2** · **Uvicorn**
- **PostgreSQL 16** (`psycopg 3`) / локальный **SQLite**
- **Redis 7** + **ARQ** (асинхронная очередь фоновых задач)
- **Tenacity** (exponential backoff ретраи для LLM API)
- **Docker** & **Docker Compose** · **GitHub Actions** (`ruff`, `pytest`, `docker build`)

## Архитектура

```mermaid
flowchart LR
    Client["Client / Swagger UI"] -->|"HTTP + Bearer Token"| API["FastAPI (api)"]
    API -->|"Read / Write"| DB[("PostgreSQL 16")]
    API -->|"Enqueue job (202 Accepted)"| Redis[("Redis 7")]
    Redis -->|"Consume batch_job"| Worker["ARQ Worker (worker)"]
    Worker -->|"Save evaluations & progress"| DB
    Worker -->|"Bounded concurrency + Tenacity retries"| LLM["OpenAI-compatible LLM API"]
```

## Быстрый запуск (Docker Compose)

1. Скопируйте `.env.example` в `.env` и при необходимости заполните `LLM_API_KEY` или `LLM_API_KEYS`, а также `API_AUTH_TOKEN` (минимум 32 символа при `APP_ENV=production`):

```bash
cp .env.example .env
```

2. Поднимите сервисы (`db`, `redis`, `api`, `worker`) и примените миграции PostgreSQL:

```bash
docker compose up -d --build db redis
docker compose run --rm api python -m backend.migrate_postgres --seed-demo
docker compose up --build
```

3. Откройте интерактивную документацию Swagger UI:
   - API: `https://convanalys-production.up.railway.app`
   - Swagger UI: [`https://convanalys-production.up.railway.app/docs`](https://convanalys-production.up.railway.app/docs)
   - Healthcheck: `https://convanalys-production.up.railway.app/health`

## Примеры `curl`-запросов

> Если задан `API_AUTH_TOKEN`, передавайте заголовок `-H "Authorization: Bearer <YOUR_TOKEN>"`.

### 1. Загрузка датасета (JSON / CSV)

```bash
curl -X POST "https://convanalys-production.up.railway.app/api/conversations/upload?group_id=SUPPORT_Q4" \
  -H "Authorization: Bearer $API_AUTH_TOKEN" \
  -F "file=@dataset.json"
```

### 2. Запуск пакетной оценки (фоновая очередь Redis)

```bash
curl -X POST "https://convanalys-production.up.railway.app/api/evaluate-batch" \
  -H "Authorization: Bearer $API_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"group_id": "SUPPORT_Q4", "only_missing": true}'
```

Ответ `202 Accepted`:

```json
{"batch_id": "batch_9f1c...", "status": "pending", "total": 25}
```

### 3. Проверка статуса и прогресса батча

```bash
curl "https://convanalys-production.up.railway.app/api/batches/batch_9f1c..." \
  -H "Authorization: Bearer $API_AUTH_TOKEN"
```

### 4. Создание и решение апелляции

```bash
# Создать апелляцию
curl -X POST "https://convanalys-production.up.railway.app/api/appeals" \
  -H "Authorization: Bearer $API_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"evaluation_id": "ev_...", "criterion_id": "c01_contact", "comment": "Оператор поздоровался в первом сообщении"}'

# Принять решение по апелляции (uphold или change)
curl -X POST "https://convanalys-production.up.railway.app/api/appeals/ap_.../decide" \
  -H "Authorization: Bearer $API_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"action": "change", "answer": "yes", "reason": "Подтверждено по транскрипту"}'
```

## Streamlit-интерфейс

Установите зависимости интерфейса и запустите его из корня проекта:

```bash
python -m pip install -r frontend/requirements.txt
streamlit run frontend/streamlit_app.py
```

Адрес API задаётся через `API_BASE_URL` , токен — через `API_AUTH_TOKEN`; оба параметра также можно задать в secrets Streamlit. Для Streamlit Community Cloud укажите `frontend/streamlit_app.py` как **Main file path**, добавьте зависимости из `frontend/requirements.txt` и задайте `API_BASE_URL` и при необходимости `API_AUTH_TOKEN` в настройках Secrets.

## Локальный запуск тестов и линтера

> Если виртуальное окружение `.venv` уже создано, пропустите первый шаг с `venv` (перезапись запущенного `.venv\Scripts\python.exe` в Windows вызовет ошибку доступа).

### Сквозная проверка API

Запустите FastAPI-сервер и worker (для пакетной оценки нужен Redis), затем выполните из корня проекта:

```bash
python scripts/smoke_test.py
```

Скрипт использует `https://convanalys-production.up.railway.app` по умолчанию. URL можно задать через `BASE_URL` или аргумент `--base-url`; если в `.env` или окружении задан `API_AUTH_TOKEN`, он будет передан как Bearer-токен.

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt ruff
.venv/bin/python -m ruff check --config backend/pyproject.toml .
cd backend && PYTHONUTF8=1 ../.venv/bin/python -m pytest -q
```

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ruff
.\.venv\Scripts\python.exe -m ruff check --config backend/pyproject.toml .
Set-Location backend
$env:PYTHONUTF8 = "1"
..\.venv\Scripts\python.exe -m pytest -q
```
