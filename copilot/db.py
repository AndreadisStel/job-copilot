"""SQLite tracker for job applications."""
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

STATUSES = ["interested", "applied", "interviewing", "offer", "rejected", "closed", "on_hold"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    company TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT,
    location TEXT,
    status TEXT NOT NULL DEFAULT 'interested',
    fit_score INTEGER,
    summary TEXT,
    report_path TEXT,
    next_action TEXT,
    next_action_date TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(company, title)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    note TEXT
);
"""

JOB_FIELDS = ["company", "title", "url", "location", "status", "fit_score", "summary",
              "report_path", "next_action", "next_action_date"]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Tracker:
    def __init__(self, path: str | Path):
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def _event(self, job_id: int, kind: str, note: str | None = None) -> None:
        self.conn.execute("INSERT INTO events (job_id, at, kind, note) VALUES (?, ?, ?, ?)",
                          (job_id, _now(), kind, note))

    def upsert_job(self, company: str, title: str, **fields) -> int:
        """Insert a job, or update it if (company, title) already exists. Returns the job id."""
        fields = {k: v for k, v in fields.items() if k in JOB_FIELDS and v is not None}
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        row = self.conn.execute("SELECT id FROM jobs WHERE company = ? AND title = ?",
                                (company, title)).fetchone()
        if row:
            job_id = row["id"]
            if fields:
                sets = ", ".join(f"{k} = ?" for k in fields)
                self.conn.execute(f"UPDATE jobs SET {sets}, updated_at = ? WHERE id = ?",
                                  [*fields.values(), _now(), job_id])
            self._event(job_id, "updated", ", ".join(fields) or None)
        else:
            cols = ["company", "title", *fields, "created_at", "updated_at"]
            vals = [company, title, *fields.values(), _now(), _now()]
            cur = self.conn.execute(
                f"INSERT INTO jobs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals)
            job_id = cur.lastrowid
            self._event(job_id, "created")
        self.conn.commit()
        return job_id

    def set_status(self, job_id: int, status: str, note: str | None = None) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        cur = self.conn.execute("UPDATE jobs SET status = ?, updated_at = ? WHERE id = ?",
                                (status, _now(), job_id))
        if cur.rowcount == 0:
            raise ValueError(f"no job with id {job_id}")
        self._event(job_id, f"status:{status}", note)
        self.conn.commit()

    def get(self, job_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list_jobs(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self.conn.execute("SELECT * FROM jobs WHERE status = ? ORDER BY updated_at DESC",
                                     (status,)).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM jobs ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def due_actions(self, within_days: int = 7) -> list[dict]:
        """Jobs with a next action due within the given number of days (or overdue)."""
        limit = (date.today() + timedelta(days=within_days)).isoformat()
        rows = self.conn.execute(
            "SELECT * FROM jobs WHERE next_action IS NOT NULL AND next_action_date IS NOT NULL "
            "AND next_action_date <= ? AND status NOT IN ('rejected', 'closed', 'offer') "
            "ORDER BY next_action_date", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def events(self, job_id: int) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM events WHERE job_id = ? ORDER BY at", (job_id,))
        return [dict(r) for r in rows]
