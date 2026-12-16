"""Tools the agent can call: JSON schemas for the model + Python implementations."""
import json
import re
from datetime import date
from pathlib import Path

from .db import STATUSES, Tracker
from .fetch import fetch_posting
from .profile import Profile

TOOL_SPECS = [
    {
        "name": "fetch_job_posting",
        "description": "Download a job posting and return its text. Accepts a URL or a local "
                       "file path (.txt or .html). LinkedIn often needs a login, so a file may be given instead.",
        "input_schema": {
            "type": "object",
            "properties": {"source": {"type": "string", "description": "URL or local file path"}},
            "required": ["source"],
        },
    },
    {
        "name": "search_profile",
        "description": "Search the candidate's own documents (CV, project READMEs, notes) for evidence "
                       "related to a requirement. Returns the best-matching passages with their source file. "
                       "Call it once per requirement, using the key technical words of that requirement.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "description": "number of passages, default 4", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "save_job",
        "description": "Create or update a job in the application tracker. Jobs are identified by "
                       "company + title. Returns the job id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "company": {"type": "string"},
                "title": {"type": "string"},
                "url": {"type": "string"},
                "location": {"type": "string"},
                "fit_score": {"type": "integer", "minimum": 1, "maximum": 10},
                "summary": {"type": "string", "description": "one or two sentences on the role and the fit"},
                "next_action": {"type": "string"},
                "next_action_date": {"type": "string", "description": "YYYY-MM-DD"},
            },
            "required": ["company", "title"],
        },
    },
    {
        "name": "update_job_status",
        "description": f"Change a job's status. Allowed: {', '.join(STATUSES)}.",
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "integer"},
                "status": {"type": "string", "enum": STATUSES},
                "note": {"type": "string"},
            },
            "required": ["job_id", "status"],
        },
    },
    {
        "name": "list_jobs",
        "description": "List tracked jobs, optionally filtered by status, plus any actions due in the next 7 days.",
        "input_schema": {
            "type": "object",
            "properties": {"status": {"type": "string", "enum": STATUSES}},
        },
    },
    {
        "name": "write_report",
        "description": "Save a Markdown report (e.g. the fit analysis) to the reports folder and link it to a job.",
        "input_schema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "integer"},
                "markdown": {"type": "string"},
            },
            "required": ["job_id", "markdown"],
        },
    },
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


class Toolbox:
    def __init__(self, tracker: Tracker, profile: Profile, reports_dir: str | Path):
        self.tracker = tracker
        self.profile = profile
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def run(self, name: str, args: dict) -> tuple[str, bool]:
        """Execute a tool. Returns (content, is_error)."""
        try:
            fn = getattr(self, f"_t_{name}")
        except AttributeError:
            return f"Unknown tool: {name}", True
        try:
            result = fn(**args)
        except Exception as exc:  # tool errors go back to the model, which can recover
            return f"{type(exc).__name__}: {exc}", True
        return (result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)), False

    def _t_fetch_job_posting(self, source: str) -> str:
        return fetch_posting(source)

    def _t_search_profile(self, query: str, k: int = 4) -> list[dict]:
        hits = self.profile.search(query, k)
        return hits or [{"note": "no matching evidence found in the profile documents"}]

    def _t_save_job(self, company: str, title: str, **fields) -> dict:
        return {"job_id": self.tracker.upsert_job(company, title, **fields)}

    def _t_update_job_status(self, job_id: int, status: str, note: str | None = None) -> str:
        self.tracker.set_status(job_id, status, note)
        return f"job {job_id} -> {status}"

    def _t_list_jobs(self, status: str | None = None) -> dict:
        cols = ["id", "company", "title", "status", "fit_score", "next_action", "next_action_date"]
        jobs = [{c: j[c] for c in cols} for j in self.tracker.list_jobs(status)]
        due = [{c: j[c] for c in cols} for j in self.tracker.due_actions(7)]
        return {"today": date.today().isoformat(), "jobs": jobs, "due_within_7_days": due}

    def _t_write_report(self, job_id: int, markdown: str) -> str:
        job = self.tracker.get(job_id)
        if not job:
            raise ValueError(f"no job with id {job_id}")
        path = self.reports_dir / f"{job_id:03d}-{_slug(job['company'])}-{_slug(job['title'])}.md"
        path.write_text(markdown, encoding="utf-8")
        self.tracker.upsert_job(job["company"], job["title"], report_path=str(path))
        return f"saved {path}"
