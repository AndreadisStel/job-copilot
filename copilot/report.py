"""The fit analysis as data: check it against the evidence the agent really retrieved, then render it.

The model fills a strict JSON schema (the submit_analysis tool). The checks below are what turn the
honesty rules of the system prompt into guarantees: a requirement rated STRONG or PARTIAL must cite
evidence, and every cited chunk id must have been returned by search_profile in this run.
"""

RATINGS = ["STRONG", "PARTIAL", "GAP"]
KINDS = ["must", "nice"]
MAX_BULLETS = 5
MAX_GAPS = 3

_EVIDENCE_IDS = {"type": "array", "items": {"type": "string"},
                 "description": "chunk ids from search_profile results, e.g. 'cv.tex#3'"}

ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "company": {"type": "string"},
        "title": {"type": "string"},
        "url": {"type": "string", "description": "the posting URL or file path"},
        "location": {"type": "string"},
        "fit_score": {"type": "integer", "description": "1 (poor) to 10 (excellent)"},
        "fit_summary": {"type": "string", "description": "two or three sentences explaining the score"},
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "requirement": {"type": "string"},
                    "kind": {"type": "string", "enum": KINDS},
                    "rating": {"type": "string", "enum": RATINGS},
                    "evidence_ids": _EVIDENCE_IDS,
                    "note": {"type": "string", "description": "one line: what the evidence shows or lacks"},
                },
                "required": ["requirement", "kind", "rating", "evidence_ids", "note"],
                "additionalProperties": False,
            },
        },
        "top_gaps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"gap": {"type": "string"}, "how_to_close": {"type": "string"}},
                "required": ["gap", "how_to_close"],
                "additionalProperties": False,
            },
        },
        "cv_bullets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "evidence_ids": _EVIDENCE_IDS},
                "required": ["text", "evidence_ids"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["company", "title", "fit_score", "fit_summary", "requirements", "top_gaps", "cv_bullets"],
    "additionalProperties": False,
}


def check_analysis(a: dict, seen: dict[str, dict]) -> list[str]:
    """Return a list of problems (empty = the analysis is grounded). `seen` maps chunk id -> hit."""
    problems = []
    if not 1 <= a.get("fit_score", 0) <= 10:
        problems.append("fit_score must be between 1 and 10")
    if not a.get("requirements"):
        problems.append("requirements is empty: list every requirement of the posting")
    for i, r in enumerate(a.get("requirements", []), start=1):
        name = f"requirement {i} ({r['requirement'][:40]!r})"
        if r["rating"] in ("STRONG", "PARTIAL") and not r["evidence_ids"]:
            problems.append(f"{name} is rated {r['rating']} but cites no evidence; cite ids or rate it GAP")
        if r["rating"] == "GAP" and r["evidence_ids"]:
            problems.append(f"{name} is rated GAP but cites evidence; a GAP has no evidence")
        for eid in r["evidence_ids"]:
            if eid not in seen:
                problems.append(f"{name} cites {eid!r}, which search_profile did not return in this run")
    if len(a.get("top_gaps", [])) > MAX_GAPS:
        problems.append(f"top_gaps has more than {MAX_GAPS} items")
    if len(a.get("cv_bullets", [])) > MAX_BULLETS:
        problems.append(f"cv_bullets has more than {MAX_BULLETS} items")
    for i, b in enumerate(a.get("cv_bullets", []), start=1):
        if not b["evidence_ids"]:
            problems.append(f"cv bullet {i} cites no evidence; bullets may only rephrase retrieved evidence")
        for eid in b["evidence_ids"]:
            if eid not in seen:
                problems.append(f"cv bullet {i} cites {eid!r}, which search_profile did not return in this run")
    return problems


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(a: dict, seen: dict[str, dict]) -> str:
    """Render a checked analysis as the Markdown report. Code writes the layout, not the model."""
    out = [f"# Fit analysis: {a['title']}, {a['company']}", ""]
    if a.get("url"):
        out += [f"Source: {a['url']}", ""]
    out += [f"## Fit score: {a['fit_score']}/10", "", a["fit_summary"], ""]
    for kind, heading in (("must", "Must-have"), ("nice", "Nice-to-have")):
        reqs = [r for r in a["requirements"] if r["kind"] == kind]
        if not reqs:
            continue
        out += [f"## {heading} requirements", "", "| Requirement | Rating | Evidence | Note |",
                "|---|---|---|---|"]
        out += [f"| {_cell(r['requirement'])} | {r['rating']} | {', '.join(r['evidence_ids']) or '-'} "
                f"| {_cell(r['note'])} |" for r in reqs]
        out.append("")
    if a["top_gaps"]:
        out += ["## Most important gaps", ""]
        out += [f"{i}. **{g['gap']}** {g['how_to_close']}" for i, g in enumerate(a["top_gaps"], start=1)]
        out.append("")
    if a["cv_bullets"]:
        out += ["## CV bullets (rephrased from the cited evidence)", ""]
        out += [f"- {b['text']} ({', '.join(b['evidence_ids'])})" for b in a["cv_bullets"]]
        out.append("")
    cited = sorted({e for r in a["requirements"] for e in r["evidence_ids"]}
                   | {e for b in a["cv_bullets"] for e in b["evidence_ids"]})
    if cited:
        out += ["## Evidence", ""]
        for eid in cited:
            snippet = " ".join(seen[eid]["text"].split())
            out.append(f"- **{eid}**: {snippet[:300]}{'...' if len(snippet) > 300 else ''}")
        out.append("")
    return "\n".join(out)
