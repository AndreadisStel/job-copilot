"""The eval harness, end to end with fake clients: no API key, no cost."""
import json
from types import SimpleNamespace as NS

import pytest

from copilot.evaluation import (
    formula_fit,
    keyword_candidates,
    load_labels,
    match,
    run_eval,
    score_run,
)

LABEL = '''
posting = "ad.txt"
company = "Acme"
title = "GPU Eng"
fit_score = 0

[[req]]
id = "cuda"
kind = "must"
text = "GPU programming with CUDA"
keywords = ["cuda"]
rating = "STRONG"

[[req]]
id = "k8s"
kind = "must"
text = "Kubernetes in production"
keywords = ["kubernetes", "k8s"]
rating = "GAP"

[[req]]
id = "mpi"
kind = "nice"
text = "Distributed computing with MPI"
keywords = ["mpi"]
rating = "PARTIAL"
'''


def test_formula_fit():
    reqs = [{"kind": "must", "rating": "STRONG"}, {"kind": "must", "rating": "GAP"},
            {"kind": "nice", "rating": "PARTIAL"}]
    # (2*1 + 2*0 + 1*0.5) / 5 = 0.5 -> 1 + 9*0.5 = 5.5
    assert formula_fit(reqs) == 5.5


def test_labels_with_todo_are_refused(tmp_path):
    (tmp_path / "x.toml").write_text(LABEL.replace('rating = "GAP"', 'rating = "TODO"'))
    with pytest.raises(ValueError, match="k8s"):
        load_labels(tmp_path)


def test_keyword_then_llm_matching():
    gold = [{"id": "cuda", "keywords": ["cuda"]}, {"id": "gpu", "keywords": ["gpu"]},
            {"id": "mpi", "keywords": ["mpi"]}]
    agent = [{"requirement": "CUDA kernels"},           # unique keyword hit
             {"requirement": "GPU programming in CUDA"},  # two hits: LLM decides
             {"requirement": "Message passing"},          # no hit: LLM decides
             {"requirement": "Team player"}]              # LLM says none
    assert keyword_candidates("GPU programming in CUDA", gold) == ["cuda", "gpu"]
    llm = {0: "gpu", 1: "cuda", 2: "mpi", 3: "none"}
    m = match(agent, gold, llm)
    assert m["mapping"] == {0: "cuda", 1: "cuda", 2: "mpi"}
    assert (m["by_keyword"], m["by_llm"]) == (1, 2)
    assert m["how"] == {0: "keyword", 1: "llm", 2: "llm"}
    assert m["agreement"] == 0.0 and m["compared"] == 1   # the LLM disagreed on item 0


def test_score_run_counts_over_rating():
    gold = load_labels_from_text(LABEL)
    analysis = {"fit_score": 8, "requirements": [
        {"requirement": "CUDA", "kind": "must", "rating": "STRONG"},
        {"requirement": "Kubernetes", "kind": "must", "rating": "PARTIAL"},   # gold says GAP
        {"requirement": "Agile", "kind": "nice", "rating": "GAP"}]}           # not in gold
    s = score_run(analysis, gold, {"mapping": {0: "cuda", 1: "k8s"}, "how": {0: "keyword", 1: "keyword"},
                                   "by_keyword": 2, "by_llm": 0, "agreement": None, "compared": 0})
    assert [x["gold"] for x in s["matches"]] == ["cuda", "k8s", None]
    assert s["recall"] == pytest.approx(2 / 3) and s["recall_must"] == 1.0
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["rating_exact"] == 0.5 and s["over_rating"] == 0.5 and s["under_rating"] == 0
    assert s["missed"] == ["mpi"]
    assert s["fit_gap_stated"] == round(8 - formula_fit(gold), 1)


def load_labels_from_text(text):
    import tomllib
    return tomllib.loads(text)["req"]


class FakeAgentClient:
    """Fetches the posting, searches, submits an analysis, then answers."""

    def __init__(self):
        self.messages = self
        self.n = 0

    def create(self, **kw):
        self.n += 1
        step = len([m for m in kw["messages"] if m["role"] == "assistant"])
        usage = NS(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0,
                   cache_creation_input_tokens=0)
        if step == 0:
            path = kw["messages"][0]["content"].split(": ", 1)[1]
            blocks = [NS(type="tool_use", id="a", name="fetch_job_posting", input={"source": path}),
                      NS(type="tool_use", id="b", name="search_profile", input={"query": "CUDA"})]
            return NS(content=blocks, stop_reason="tool_use", usage=usage)
        if step == 1:
            results = kw["messages"][-1]["content"]
            cid = json.loads(results[1]["content"])[0]["id"]
            analysis = {"company": "Acme", "title": "GPU Eng", "fit_score": 6, "fit_summary": "ok",
                        "requirements": [
                            {"requirement": "CUDA experience", "kind": "must", "rating": "STRONG",
                             "evidence_ids": [cid], "note": "n"},
                            {"requirement": "Kubernetes", "kind": "must", "rating": "GAP",
                             "evidence_ids": [], "note": "n"}],
                        "top_gaps": [], "cv_bullets": []}
            return NS(content=[NS(type="tool_use", id="c", name="submit_analysis", input=analysis)],
                      stop_reason="tool_use", usage=usage)
        return NS(content=[NS(type="text", text="done")], stop_reason="end_turn", usage=usage)


class FakeJudge:
    def __init__(self):
        self.messages = self
        self.calls = 0

    def create(self, **kw):
        self.calls += 1
        assert kw["output_config"]["format"]["type"] == "json_schema"
        text = json.dumps({"matches": [{"agent_index": 0, "gold_id": "cuda"},
                                       {"agent_index": 1, "gold_id": "k8s"}]})
        return NS(content=[NS(type="text", text=text)])


def test_run_eval_end_to_end(tmp_path):
    (tmp_path / "evals" / "labels").mkdir(parents=True)
    (tmp_path / "evals" / "labels" / "acme.toml").write_text(LABEL)
    (tmp_path / "postings").mkdir()
    (tmp_path / "postings" / "ad.txt").write_text("Requirements: CUDA, Kubernetes, MPI. " * 20)
    (tmp_path / "profile").mkdir()
    (tmp_path / "profile" / "cv.md").write_text("Graphlet transformations in CUDA. Distributed k-NN with MPI.")
    judge = FakeJudge()
    result = run_eval(tmp_path, ["claude-haiku-5-5"], repeats=2, client=FakeAgentClient(),
                      judge_client=judge)
    agg = result["aggregate"]["claude-haiku-5-5"]
    assert agg["runs"] == 2 and agg["completed"] == 2 and agg["first_try_accepted"] == 2
    assert agg["overall"]["recall"]["mean"] == pytest.approx(2 / 3, abs=1e-3)
    assert agg["overall"]["rating_exact"]["mean"] == 1.0
    assert agg["overall"]["matcher_agreement"]["mean"] == 1.0
    assert judge.calls == 2
    # public summary has numbers only: no gold ratings, no requirement texts
    public = next((tmp_path / "results").glob("eval-*.json")).read_text()
    assert "GPU programming with CUDA" not in public and "STRONG" not in public
    assert "acme" not in public.lower() and "posting-A" in public    # no job names, only aliases
    aliases = json.loads(next((tmp_path / "evals" / "runs").glob("*/aliases.json")).read_text())
    assert aliases == {"acme": "posting-A"}
    # real data untouched: runs live in their own folders
    assert not (tmp_path / "jobs.db").exists()
    assert len(list((tmp_path / "evals" / "runs").rglob("row.json"))) == 2
