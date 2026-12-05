BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS batch_jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    total INTEGER NOT NULL,
    processed INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    error TEXT,
    errors TEXT NOT NULL DEFAULT '[]'
);

PRAGMA user_version = 4;
COMMIT;
