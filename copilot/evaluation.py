"""Evaluation: run the agent on labelled postings and measure how often it agrees with the candidate.

Gold labels (evals/labels/*.toml, private) list each posting's requirements with the candidate's
own rating. For every run we:
  1. run `analyze` in a throw-away folder (own jobs.db, reports, traces), so real data is untouched;
  2. match the agent's requirements to the gold ones: keywords first, an LLM for what keywords
     can't decide, and the LLM's answers on keyword-decided items give the matcher's agreement rate;
  3. compute recall, precision, rating agreement, over-rating, fit scores, cost and latency.
"""
import json
import statistics
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .agent import Agent
from .db import Tracker
from .profile import Profile
from .report import KINDS, RATINGS
from .tools import Toolbox

RATING_VALUE = {"STRONG": 1.0, "PARTIAL": 0.5, "GAP": 0.0}
KIND_WEIGHT = {"must": 2, "nice": 1}
# USD per million tokens (input, output), first-party API, December 2026
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00),
          "claude-opus-5-5": (4.00, 20.00)}
CACHE_READ_FACTOR = 0.1   # cache reads cost 10% of the input price
CACHE_WRITE_FACTOR = 1.25  # 5-minute cache writes cost 125% of the input price


# ---------- labels ----------

@dataclass
class Label:
    name: str
    posting: str
    company: str
    title: str
    reqs: list[dict]


def load_labels(folder: str | Path) -> list[Label]:
    labels = []
    for path in sorted(Path(folder).glob("*.toml")):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        reqs = data.get("req", [])
        problems = []
        ids = [r.get("id") for r in reqs]
        if len(ids) != len(set(ids)):
            problems.append("duplicate requirement ids")
        for r in reqs:
            if r.get("rating") not in RATINGS:
                problems.append(f"{r.get('id')}: rating must be one of {RATINGS}, got {r.get('rating')!r}")
            if r.get("kind") not in KINDS:
                problems.append(f"{r.get('id')}: kind must be one of {KINDS}")
            if not r.get("keywords"):
                problems.append(f"{r.get('id')}: needs at least one keyword")
        if not reqs:
            problems.append("no [[req]] entries")
        if problems:
            raise ValueError(f"{path.name}: " + "; ".join(problems))
        labels.append(Label(path.stem, data["posting"], data["company"], data["title"], reqs))
    return labels


def formula_fit(reqs: list[dict]) -> float:
    """Fit score from ratings: must counts double; STRONG 1, PARTIAL 0.5, GAP 0; scaled to 1-10."""
    weight = sum(KIND_WEIGHT[r["kind"]] for r in reqs)
    if not weight:
        return 1.0
    points = sum(KIND_WEIGHT[r["kind"]] * RATING_VALUE[r["rating"]] for r in reqs) / weight
    return round(1 + 9 * points, 1)


# ---------- matching ----------

def keyword_candidates(text: str, gold: list[dict]) -> list[str]:
    low = text.lower()
    return [g["id"] for g in gold if any(k.lower() in low for k in g["keywords"])]


MATCH_SCHEMA_TEMPLATE = {
    "type": "object",
    "properties": {"matches": {"type": "array", "items": {
        "type": "object",
        "properties": {"agent_index": {"type": "integer"}, "gold_id": {"type": "string", "enum": []}},
        "required": ["agent_index", "gold_id"], "additionalProperties": False}}},
    "required": ["matches"], "additionalProperties": False,
}


def llm_match(client, model: str, agent_reqs: list[dict], gold: list[dict]) -> dict[int, str]:
    """Ask a model to map each agent requirement to a gold id or 'none'. Returns {index: id}."""
    schema = json.loads(json.dumps(MATCH_SCHEMA_TEMPLATE))
    schema["properties"]["matches"]["items"]["properties"]["gold_id"]["enum"] = \
        [g["id"] for g in gold] + ["none"]
    gold_lines = "\n".join(f"- {g['id']}: {g['text']}" for g in gold)
    agent_lines = "\n".join(f"{i}. {r['requirement']}" for i, r in enumerate(agent_reqs))
    prompt = ("Match job requirements. The GOLD list is the reference list for one job posting. "
              "The AGENT list was written by an assistant reading the same posting. For every agent "
              "item, give the id of the gold item that states the same requirement, or 'none' if no "
              "gold item does. Several agent items may map to the same gold id.\n\n"
              f"GOLD:\n{gold_lines}\n\nAGENT:\n{agent_lines}")
    resp = client.messages.create(
        model=model, max_tokens=4000, messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}})
    text = next(b.text for b in resp.content if b.type == "text")
    return {m["agent_index"]: m["gold_id"] for m in json.loads(text)["matches"]
            if 0 <= m["agent_index"] < len(agent_reqs)}


def match(agent_reqs: list[dict], gold: list[dict], llm: dict[int, str] | None) -> dict:
    """Combine keyword and LLM matching. A unique keyword hit wins; otherwise the LLM decides."""
    mapping, how, by_keyword, by_llm, agree, compared = {}, {}, 0, 0, 0, 0
    for i, r in enumerate(agent_reqs):
        cands = keyword_candidates(r["requirement"], gold)
        if len(cands) == 1:
            mapping[i] = cands[0]
            how[i] = "keyword"
            by_keyword += 1
            if llm is not None and i in llm:
                compared += 1
                agree += llm[i] == cands[0]
        elif llm is not None and llm.get(i, "none") != "none":
            mapping[i] = llm[i]
            how[i] = "llm"
            by_llm += 1
    return {"mapping": mapping, "how": how, "by_keyword": by_keyword, "by_llm": by_llm,
            "agreement": (agree / compared) if compared else None, "compared": compared}


# ---------- scoring ----------

def score_run(analysis: dict, gold: list[dict], m: dict) -> dict:
    agent_reqs = analysis["requirements"]
    gold_by_id = {g["id"]: g for g in gold}
    # if the agent split one gold requirement in two, take its most generous rating (strict test
    # for over-rating)
    agent_rating: dict[str, str] = {}
    for i, gid in m["mapping"].items():
        r = agent_reqs[i]["rating"]
        if gid not in agent_rating or RATING_VALUE[r] > RATING_VALUE[agent_rating[gid]]:
            agent_rating[gid] = r
    found = set(agent_rating)
    must = [g["id"] for g in gold if g["kind"] == "must"]
    pairs = [(agent_rating[gid], gold_by_id[gid]["rating"]) for gid in found]
    over = sum(RATING_VALUE[a] > RATING_VALUE[g] for a, g in pairs)
    under = sum(RATING_VALUE[a] < RATING_VALUE[g] for a, g in pairs)
    return {
        "gold_reqs": len(gold), "agent_reqs": len(agent_reqs),
        "recall": len(found) / len(gold),
        "recall_must": len(found & set(must)) / len(must) if must else None,
        "precision": len(m["mapping"]) / len(agent_reqs) if agent_reqs else 0.0,
        "rating_exact": sum(a == g for a, g in pairs) / len(pairs) if pairs else None,
        "over_rating": over / len(pairs) if pairs else None,
        "under_rating": under / len(pairs) if pairs else None,
        "fit_gold_formula": formula_fit(gold),
        "fit_agent_formula": formula_fit(agent_reqs) if agent_reqs else None,
        "fit_agent_stated": analysis["fit_score"],
        # how far the agent's fit scores are from the one computed from the candidate's ratings
        "fit_gap_stated": round(analysis["fit_score"] - formula_fit(gold), 1),
        "fit_gap_formula": round(formula_fit(agent_reqs) - formula_fit(gold), 1) if agent_reqs else None,
        "matched_by_keyword": m["by_keyword"], "matched_by_llm": m["by_llm"],
        "matcher_agreement": m["agreement"], "matcher_compared": m["compared"],
        "mismatches": [{"gold": gid, "agent": a, "gold_rating": gold_by_id[gid]["rating"]}
                       for gid, a in agent_rating.items() if a != gold_by_id[gid]["rating"]],
        "missed": [gid for gid in gold_by_id if gid not in found],
        # private audit trail (stays in evals/runs/): which agent item went to which gold id, and how
        "matches": [{"agent": r["requirement"], "rating": r["rating"], "gold": m["mapping"].get(i),
                     "how": m["how"].get(i)} for i, r in enumerate(agent_reqs)],
    }


def cost_usd(model: str, stats) -> float | None:
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    return round((stats.input_tokens * pin + stats.cache_read_tokens * pin * CACHE_READ_FACTOR
                  + stats.cache_write_tokens * pin * CACHE_WRITE_FACTOR
                  + stats.output_tokens * pout) / 1e6, 4)


def submit_rejections(trace_path: Path, run_id: str) -> int:
    if not trace_path.exists():
        return 0
    lines = [json.loads(ln) for ln in trace_path.read_text().splitlines() if ln.strip()]
    return sum(1 for e in lines if e.get("run_id") == run_id and e.get("event") == "tool"
               and e.get("name") == "submit_analysis" and e.get("is_error"))


# ---------- running ----------

def run_one(label: Label, model: str, run_dir: Path, profile: Profile, postings_dir: Path,
            client=None, judge_client=None, judge_model: str = "claude-haiku-5-5") -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    toolbox = Toolbox(Tracker(run_dir / "jobs.db"), profile, run_dir / "reports",
                      allowed_dirs=[postings_dir])
    agent = Agent(toolbox, client=client, model=model, trace_path=run_dir / "traces.jsonl",
                  verbose=False)
    _, stats = agent.ask(f"Analyse this job posting for me: {postings_dir / label.posting}")
    row = {"posting": label.name, "model": model, "run_id": stats.run_id, "status": stats.status,
           "steps": stats.steps, "tool_calls": stats.tool_calls,
           "input_tokens": stats.input_tokens, "output_tokens": stats.output_tokens,
           "cache_read_tokens": stats.cache_read_tokens, "cache_write_tokens": stats.cache_write_tokens,
           "seconds": round(stats.seconds, 1), "cost_usd": cost_usd(model, stats),
           "submit_rejections": submit_rejections(run_dir / "traces.jsonl", stats.run_id)}
    analysis = toolbox.last_analysis
    row["submitted"] = analysis is not None
    if analysis:
        llm = None
        if judge_client is not None:
            llm = llm_match(judge_client, judge_model, analysis["requirements"], label.reqs)
        row.update(score_run(analysis, label.reqs, match(analysis["requirements"], label.reqs, llm)))
    (run_dir / "row.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
    return row


def _mean_sd(values: list) -> dict | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {"mean": round(statistics.fmean(vals), 3),
            "sd": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0, "n": len(vals)}


METRICS = ["recall", "recall_must", "precision", "rating_exact", "over_rating", "under_rating",
           "fit_gap_stated", "fit_gap_formula", "matcher_agreement", "submit_rejections",
           "steps", "tool_calls", "input_tokens", "output_tokens", "seconds", "cost_usd"]


def public_aliases(names: list[str]) -> dict[str, str]:
    """Neutral names for the public summary: posting-A, posting-B, ... in file-name order."""
    return {n: f"posting-{chr(ord('A') + i)}" for i, n in enumerate(sorted(names))}


def anonymize(result: dict) -> dict:
    """Replace posting names in a summary with neutral aliases. Returns the alias map (keep private)."""
    aliases = public_aliases(result["postings"])
    result["postings"] = [aliases[p] for p in result["postings"]]
    for a in result["aggregate"].values():
        a["per_posting"] = {aliases[p]: v for p, v in a["per_posting"].items()}
    return aliases


def aggregate(rows: list[dict]) -> dict:
    """Mean and standard deviation per model, overall and per posting. Holds no gold ratings."""
    out = {}
    for model in sorted({r["model"] for r in rows}):
        mrows = [r for r in rows if r["model"] == model]
        ok = [r for r in mrows if r.get("submitted")]
        out[model] = {
            "runs": len(mrows), "completed": len(ok),
            "first_try_accepted": sum(r["submit_rejections"] == 0 for r in ok),
            "overall": {k: _mean_sd([r.get(k) for r in ok]) for k in METRICS},
            "per_posting": {p: {k: _mean_sd([r.get(k) for r in ok if r["posting"] == p])
                                for k in ("recall", "precision", "rating_exact", "over_rating",
                                          "fit_gap_stated")}
                            for p in sorted({r["posting"] for r in mrows})},
        }
    return out


def print_table(agg: dict) -> None:
    def f(cell, pct=False, digits=1):
        if cell is None:
            return "-"
        m, s = cell["mean"], cell["sd"]
        return f"{m:.0%} ±{s:.0%}" if pct else f"{m:.{digits}f} ±{s:.{digits}f}"
    print(f"\n{'model':<20}{'runs':>6}{'recall':>12}{'precision':>12}{'agree':>12}"
          f"{'over-rate':>12}{'cost $':>14}{'seconds':>14}")
    for model, a in agg.items():
        o = a["overall"]
        print(f"{model:<20}{a['completed']:>3}/{a['runs']:<2}{f(o['recall'], 1):>12}"
              f"{f(o['precision'], 1):>12}{f(o['rating_exact'], 1):>12}{f(o['over_rating'], 1):>12}"
              f"{f(o['cost_usd'], digits=3):>14}{f(o['seconds']):>14}")


def run_eval(home: Path, models: list[str], repeats: int, client=None, judge_client=None,
             judge_model: str = "claude-haiku-5-5", out_dir: Path | None = None) -> dict:
    labels = load_labels(home / "evals" / "labels")
    profile = Profile(home / "profile")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    runs_root = home / "evals" / "runs" / stamp
    rows = []
    for model in models:
        for label in labels:
            for n in range(1, repeats + 1):
                print(f"{model} {label.name} run {n}/{repeats} ...", flush=True)
                row = run_one(label, model, runs_root / model / f"{label.name}-{n}", profile,
                              home / "postings", client=client, judge_client=judge_client,
                              judge_model=judge_model)
                print(f"  status {row['status']}, recall {row.get('recall', 0):.0%}, "
                      f"agree {row.get('rating_exact') or 0:.0%}, {row['seconds']} s, "
                      f"${row['cost_usd']}", flush=True)
                rows.append(row)
    agg = aggregate(rows)
    result = {"date": stamp, "models": models, "repeats": repeats,
              "postings": [lb.name for lb in labels], "judge_model": judge_model if judge_client else None,
              "aggregate": agg}  # no gold ratings or requirement texts: those stay in evals/runs/
    aliases = anonymize(result)  # no company or job names in the public file
    (runs_root / "aliases.json").write_text(json.dumps(aliases, indent=2))
    out_dir = out_dir or home / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval-{stamp}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (runs_root / "rows.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print_table(agg)
    print(f"\nsummary: {out_dir / f'eval-{stamp}.json'}  (public numbers only)")
    print(f"details: {runs_root}  (git-ignored: per-run reports, mismatches, traces)")
    return result
