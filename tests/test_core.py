import json
from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest

from copilot.agent import Agent
from copilot.db import Tracker
from copilot.profile import Profile, _clean_latex, chunk_text
from copilot.tools import Toolbox


@pytest.fixture
def box(tmp_path):
    prof = tmp_path / "profile"
    prof.mkdir()
    (prof / "cv.tex").write_text(
        r"\section*{Experience}" "\n"
        r"\textbf{ML Engineering Intern -- Medoid AI}" "\n"
        r"\item Built a RAG evaluation pipeline with RAGAS and LLM-as-judge." "\n\n"
        r"\section*{Projects}" "\n"
        r"\item Distributed k-NN search with MPI; graphlet transformations in CUDA." "\n")
    (prof / "notes.md").write_text("Thesis: transformer for EEG, PyTorch, transfer learning.\n")
    (tmp_path / "postings").mkdir()
    return Toolbox(Tracker(tmp_path / "jobs.db"), Profile(prof), tmp_path / "reports",
                   allowed_dirs=[tmp_path / "postings"])


def test_profile_search_finds_evidence(box):
    hits = box.profile.search("CUDA MPI distributed", k=3)
    assert hits and hits[0]["source"] == "cv.tex"
    assert "CUDA" in hits[0]["text"]


def test_profile_search_no_match(box):
    assert box.profile.search("kubernetes helm") == []


def test_chunking_respects_size():
    text = "\n\n".join("word " * 50 for _ in range(10))
    chunks = chunk_text(text, "x", max_chars=600)
    assert len(chunks) > 1 and all(len(c.text) <= 600 for c in chunks)


def test_tracker_upsert_and_status(tmp_path):
    t = Tracker(tmp_path / "j.db")
    a = t.upsert_job("Acme", "ML Engineer", fit_score=7)
    b = t.upsert_job("Acme", "ML Engineer", summary="updated")
    assert a == b
    t.set_status(a, "applied", "sent CV")
    job = t.get(a)
    assert job["status"] == "applied" and job["summary"] == "updated" and job["fit_score"] == 7
    assert [e["kind"] for e in t.events(a)] == ["created", "updated", "status:applied"]
    with pytest.raises(ValueError):
        t.set_status(a, "bogus")


def test_due_actions(tmp_path):
    t = Tracker(tmp_path / "j.db")
    t.upsert_job("A", "x", next_action="follow up", next_action_date="2000-01-01")
    t.upsert_job("B", "y", next_action="later", next_action_date="2999-01-01")
    assert [j["company"] for j in t.due_actions(7)] == ["A"]


def test_tool_errors_are_returned_not_raised(box):
    content, is_error = box.run("update_job_status", {"job_id": 999, "status": "applied"})
    assert is_error and "no job" in content
    content, is_error = box.run("nonexistent", {})
    assert is_error


def test_fetch_local_file_and_short_text(box, tmp_path):
    f = tmp_path / "postings" / "ad.txt"
    f.write_text("Requirements: Python, PyTorch, CUDA. " * 20)
    content, is_error = box.run("fetch_job_posting", {"source": str(f)})
    assert not is_error and "PyTorch" in content
    short = tmp_path / "postings" / "short.txt"
    short.write_text("login required")
    content, is_error = box.run("fetch_job_posting", {"source": str(short)})
    assert is_error and "login" in content


class FakeClient:
    """Plays back scripted model responses so the loop can be tested without the API."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.script.pop(0)


def _tool_use(id_, name, inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def _resp(blocks, stop):
    return NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=100, output_tokens=20))


def _analysis(evidence_id):
    return {"company": "Acme", "title": "GPU Eng", "fit_score": 7, "fit_summary": "Good fit.",
            "requirements": [{"requirement": "CUDA", "kind": "must", "rating": "STRONG",
                              "evidence_ids": [evidence_id], "note": "graphlet kernels"}],
            "top_gaps": [], "cv_bullets": []}


def test_agent_loop_runs_tools_and_finishes(box, tmp_path):
    cid = box.profile.search("CUDA")[0]["id"]
    script = [
        _resp([_tool_use("t1", "search_profile", {"query": "CUDA"}),
               _tool_use("t2", "search_profile", {"query": "MPI"})], "tool_use"),
        _resp([_tool_use("t3", "submit_analysis", _analysis(cid))], "tool_use"),
        _resp([NS(type="text", text="Saved. Fit 7/10.")], "end_turn"),
    ]
    client = FakeClient(script)
    agent = Agent(box, client=client, model="test", trace_path=tmp_path / "t.jsonl", verbose=False)
    answer, stats = agent.ask("Analyse this posting")

    assert answer == "Saved. Fit 7/10."
    assert stats.steps == 3 and stats.tool_calls == 3
    assert stats.input_tokens == 300
    # tool results go back with matching ids
    results = client.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert not any(r["is_error"] for r in results)
    assert box.tracker.get(1)["report_path"].endswith(".md")
    assert stats.status == "ok"
    trace = [json.loads(l) for l in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert [r["event"] for r in trace] == ["llm", "tool", "tool", "llm", "tool", "llm", "end"]
    # every line belongs to the same run, and tool lines know their step
    assert {r["run_id"] for r in trace} == {stats.run_id}
    assert [r["step"] for r in trace if r["event"] == "tool"] == [1, 1, 2]


def test_agent_recovers_from_rejected_analysis(box, tmp_path):
    # first submission cites an id that was never retrieved; the error goes back and the model fixes it
    cid = box.profile.search("CUDA")[0]["id"]
    script = [
        _resp([_tool_use("t1", "search_profile", {"query": "CUDA"})], "tool_use"),
        _resp([_tool_use("t2", "submit_analysis", _analysis("made-up.md#9"))], "tool_use"),
        _resp([_tool_use("t3", "submit_analysis", _analysis(cid))], "tool_use"),
        _resp([NS(type="text", text="Done.")], "end_turn"),
    ]
    client = FakeClient(script)
    agent = Agent(box, client=client, model="test", trace_path=tmp_path / "t.jsonl", verbose=False)
    _, stats = agent.ask("Analyse this posting")
    events = [json.loads(ln) for ln in (tmp_path / "t.jsonl").read_text().splitlines()]
    errors = [e for e in events if e.get("event") == "tool" and e["is_error"]]
    assert len(errors) == 1 and "made-up.md#9" in errors[0]["error"]
    rejected = client.calls[2]["messages"][-1]["content"][0]
    assert rejected["is_error"] and "made-up.md#9" in rejected["content"]
    assert stats.status == "ok"
    assert box.last_analysis["requirements"][0]["evidence_ids"] == [cid]


def test_agent_stops_at_max_steps(box, tmp_path):
    loop = [_resp([_tool_use(f"t{i}", "list_jobs", {})], "tool_use") for i in range(5)]
    agent = Agent(box, client=FakeClient(loop), model="test", max_steps=3,
                  trace_path=None, verbose=False)
    answer, stats = agent.ask("loop")
    assert "maximum" in answer and stats.steps == 3 and stats.status == "max_steps"
    assert agent.messages == []  # failed run rolled back


def test_truncated_reply_does_not_run_tools(box, tmp_path):
    # the reply was cut off in the middle of a tool call: the call must not run
    script = [_resp([NS(type="text", text="Saving now"),
                     _tool_use("t1", "save_job", {"company": "Acme", "title": "GPU Eng"})], "max_tokens")]
    agent = Agent(box, client=FakeClient(script), model="test", trace_path=None, verbose=False)
    answer, stats = agent.ask("Analyse this posting")
    assert stats.status == "truncated" and "max_tokens" in answer
    assert box.tracker.list_jobs() == []
    assert agent.messages == []


def test_refusal_is_reported(box):
    resp = _resp([], "refusal")
    resp.stop_details = NS(type="refusal", category="cyber")
    agent = Agent(box, client=FakeClient([resp]), model="test", trace_path=None, verbose=False)
    answer, stats = agent.ask("something")
    assert stats.status == "refused" and "declined" in answer


class FailingClient:
    def __init__(self, exc):
        self.exc = exc
        self.messages = self

    def create(self, **kwargs):
        raise self.exc


def test_api_errors_end_the_run_cleanly(box, tmp_path):
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    errors = [anthropic.APIConnectionError(request=req),
              anthropic.RateLimitError("rate limited", response=httpx2.Response(429, request=req), body=None)]
    for exc in errors:
        agent = Agent(box, client=FailingClient(exc), model="test",
                      trace_path=tmp_path / "t.jsonl", verbose=False)
        agent.messages = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]
        answer, stats = agent.ask("Analyse this posting")
        assert stats.status == "api_error" and answer.startswith("Stopped")
        assert len(agent.messages) == 2  # earlier chat history kept, failed turn removed
    last = json.loads((tmp_path / "t.jsonl").read_text().splitlines()[-1])
    assert last["event"] == "end" and "RateLimitError" in last["error"]


@pytest.mark.parametrize("cache", [True, False])
def test_cache_breakpoints(box, cache):
    usage = NS(input_tokens=50, output_tokens=10, cache_read_input_tokens=900, cache_creation_input_tokens=0)
    resp = NS(content=[NS(type="text", text="Done.")], stop_reason="end_turn", usage=usage)
    client = FakeClient([resp])
    agent = Agent(box, client=client, model="test", cache=cache, trace_path=None, verbose=False)
    _, stats = agent.ask("hi")
    call = client.calls[0]
    if cache:
        assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert call["cache_control"] == {"type": "ephemeral"}
    else:
        assert isinstance(call["system"], str) and "cache_control" not in call
    assert stats.cache_read_tokens == 900


def test_latex_layout_is_stripped():
    tex = ("\\documentclass{article}\n\\begin{document}\n\\begin{minipage}[t]{0.74\\textwidth}\n"
           "\\vspace{0pt}\n{\\LARGE \\textbf{Jane Doe}} \\\\[4pt]\n\\end{minipage}\n"
           "\\begin{itemize}[leftmargin=*]\n\\item Wrote \\textbf{CUDA} kernels\n\\end{itemize}\n\\end{document}")
    text = _clean_latex(tex)
    assert "Jane Doe" in text and "- Wrote CUDA kernels" in text
    for noise in ("0.74", "0pt", "4pt", "[t]", "leftmargin", "article"):
        assert noise not in text
