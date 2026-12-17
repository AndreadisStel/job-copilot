"""Command line: analyze a posting, chat with the copilot, list and update jobs."""
import argparse
import os
from pathlib import Path

from .db import STATUSES, Tracker
from .profile import Profile
from .tools import Toolbox

HOME = Path(os.environ.get("COPILOT_HOME", ".")).expanduser()


def _toolbox(extra_dirs: list[Path] = ()) -> Toolbox:
    profile_dir = HOME / "profile"
    if not profile_dir.exists():
        raise SystemExit(f"Missing {profile_dir}/ - put your CV (.tex/.md/.txt) and project notes there.")
    profile = Profile(profile_dir)
    print(f"profile: {len(profile.chunks)} chunks from {profile_dir}")
    allowed = [HOME / "postings", *extra_dirs]
    return Toolbox(Tracker(HOME / "jobs.db"), profile, HOME / "reports", allowed_dirs=allowed)


def _agent(toolbox: Toolbox):
    from .agent import Agent
    return Agent(toolbox, trace_path=HOME / "traces.jsonl")


def _print_stats(stats) -> None:
    status = "" if stats.status == "ok" else f"status: {stats.status}, "
    print(f"\n[{status}run {stats.run_id}, {stats.steps} steps, {stats.tool_calls} tool calls, "
          f"{stats.input_tokens} in / {stats.output_tokens} out tokens, {stats.seconds:.1f} s]")


def cmd_analyze(args) -> None:
    source = Path(args.source).expanduser()
    # a file named on the command line is trusted, so its folder is allowed
    toolbox = _toolbox([source.parent] if source.is_file() else [])
    agent = _agent(toolbox)
    answer, stats = agent.ask(f"Analyse this job posting for me: {args.source}")
    print("\n" + answer)
    _print_stats(stats)
    if stats.status == "ok" and toolbox.last_analysis is None:
        print("warning: the agent finished without submitting a checked analysis (no report written)")
        raise SystemExit(1)
    if stats.status != "ok":
        raise SystemExit(1)  # non-zero exit code, so scripts and CI can see the run failed


def cmd_chat(args) -> None:
    agent = _agent(_toolbox())
    print("Chat with your copilot. Empty line or Ctrl+D to exit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except EOFError:
            break
        if not text:
            break
        answer, stats = agent.ask(text)
        print("\ncopilot> " + answer)
        _print_stats(stats)


def cmd_jobs(args) -> None:
    tracker = Tracker(HOME / "jobs.db")
    jobs = tracker.list_jobs(args.status)
    if not jobs:
        print("No jobs tracked yet.")
    for j in jobs:
        nxt = f" | next: {j['next_action']} ({j['next_action_date']})" if j["next_action"] else ""
        print(f"#{j['id']:<3} [{j['status']:<12}] fit {j['fit_score'] or '-':>2}  "
              f"{j['company']} - {j['title']}{nxt}")


def cmd_status(args) -> None:
    Tracker(HOME / "jobs.db").set_status(args.job_id, args.status, args.note)
    print(f"job {args.job_id} -> {args.status}")


def cmd_eval(args) -> None:
    from .evaluation import PRICES, load_labels, run_eval
    labels = load_labels(HOME / "evals" / "labels")  # fails early on a TODO rating
    runs = len(labels) * len(args.models) * args.repeats
    print(f"{len(labels)} postings x {len(args.models)} models x {args.repeats} repeats = {runs} runs")
    for m in args.models:
        if m not in PRICES:
            print(f"note: no price for {m}, its cost will show as None")
    if args.check:
        print("labels OK; --check given, so nothing was run")
        return
    import anthropic
    client = anthropic.Anthropic()
    run_eval(HOME, args.models, args.repeats, client=client,
             judge_client=None if args.no_judge else client, judge_model=args.judge_model,
             cache=not args.no_cache)


def main() -> None:
    p = argparse.ArgumentParser(prog="copilot", description="Job-search copilot")
    sub = p.add_subparsers(required=True)

    a = sub.add_parser("analyze", help="analyse a job posting (URL or .txt/.html file)")
    a.add_argument("source")
    a.set_defaults(fn=cmd_analyze)

    c = sub.add_parser("chat", help="free conversation with tool access")
    c.set_defaults(fn=cmd_chat)

    j = sub.add_parser("jobs", help="list tracked jobs")
    j.add_argument("--status", choices=STATUSES)
    j.set_defaults(fn=cmd_jobs)

    s = sub.add_parser("status", help="update a job's status")
    s.add_argument("job_id", type=int)
    s.add_argument("status", choices=STATUSES)
    s.add_argument("--note")
    s.set_defaults(fn=cmd_status)

    e = sub.add_parser("eval", help="run the agent on the labelled postings in evals/labels/")
    e.add_argument("--models", nargs="+", default=["claude-haiku-5-5"])
    e.add_argument("--repeats", type=int, default=3)
    e.add_argument("--judge-model", default="claude-haiku-5-5", help="model for the LLM matcher")
    e.add_argument("--no-judge", action="store_true", help="keyword matching only (free)")
    e.add_argument("--no-cache", action="store_true", help="turn prompt caching off (for comparison)")
    e.add_argument("--check", action="store_true", help="only validate the labels and show the plan")
    e.set_defaults(fn=cmd_eval)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
