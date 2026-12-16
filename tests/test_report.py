"""The grounding check: what makes the honesty rules a guarantee instead of a request."""
import json
from pathlib import Path

import pytest

from copilot.db import Tracker
from copilot.profile import Profile
from copilot.report import check_analysis, render_markdown
from copilot.tools import TOOL_SPECS, Toolbox


@pytest.fixture
def box(tmp_path):
    prof = tmp_path / "profile"
    prof.mkdir()
    (prof / "notes.md").write_text("Graphlet transformations in CUDA.\n\nDistributed k-NN with MPI.\n" * 3)
    return Toolbox(Tracker(tmp_path / "jobs.db"), Profile(prof), tmp_path / "reports")


def _req(rating, ids, kind="must"):
    return {"requirement": "CUDA | GPUs", "kind": kind, "rating": rating, "evidence_ids": ids, "note": "n"}


def _analysis(reqs, bullets=()):
    return {"company": "Acme", "title": "GPU Eng", "fit_score": 6, "fit_summary": "OK.",
            "requirements": reqs, "top_gaps": [{"gap": "K8s", "how_to_close": "k3s cluster"}],
            "cv_bullets": list(bullets)}


def test_chunk_ids_are_stable_and_returned(box):
    hit = box.profile.search("CUDA")[0]
    assert hit["id"].startswith("notes.md#")
    assert [c.id for c in box.profile.chunks] == [f"notes.md#{i}" for i in range(1, len(box.profile.chunks) + 1)]


def test_grounded_analysis_passes():
    seen = {"cv.tex#1": {"text": "CUDA"}}
    a = _analysis([_req("STRONG", ["cv.tex#1"]), _req("GAP", [], "nice")],
                  [{"text": "Wrote CUDA kernels", "evidence_ids": ["cv.tex#1"]}])
    assert check_analysis(a, seen) == []


@pytest.mark.parametrize("reqs,bullets,expected", [
    ([_req("STRONG", [])], [], "cites no evidence"),
    ([_req("PARTIAL", ["cv.tex#9"])], [], "did not return"),
    ([_req("GAP", ["cv.tex#1"])], [], "rated GAP but cites evidence"),
    ([_req("STRONG", ["cv.tex#1"])], [{"text": "x", "evidence_ids": []}], "cv bullet 1 cites no evidence"),
    ([_req("STRONG", ["cv.tex#1"])], [{"text": "x", "evidence_ids": ["made-up#1"]}], "cv bullet 1 cites"),
    ([], [], "requirements is empty"),
])
def test_ungrounded_analysis_is_rejected(reqs, bullets, expected):
    problems = check_analysis(_analysis(reqs, bullets), {"cv.tex#1": {"text": "CUDA"}})
    assert any(expected in p for p in problems), problems


def test_fit_score_range_is_checked():
    a = _analysis([_req("GAP", [])])
    a["fit_score"] = 11
    assert any("fit_score" in p for p in check_analysis(a, {}))


def test_submit_writes_report_and_json(box):
    hits, _ = box.run("search_profile", {"query": "CUDA"})   # through the tool, so it counts as seen
    cid = json.loads(hits)[0]["id"]
    content, is_error = box.run("submit_analysis", _analysis([_req("STRONG", [cid]), _req("GAP", [], "nice")]))
    assert not is_error, content
    job = box.tracker.get(json.loads(content)["job_id"])
    md = Path(job["report_path"]).read_text()
    assert "| CUDA \\| GPUs | STRONG |" in md          # pipes escaped inside table cells
    assert f"**{cid}**" in md and "Graphlet" in md     # evidence appendix quotes the chunk
    saved = json.loads(Path(job["report_path"]).with_suffix(".json").read_text())
    assert saved["requirements"][0]["evidence_ids"] == [cid]
    assert job["fit_score"] == 6


def test_submit_rejects_evidence_from_an_earlier_run(box):
    cid = box.profile.search("CUDA")[0]["id"]
    box.run("search_profile", {"query": "CUDA"})
    box.start_run()                                   # new run: earlier evidence no longer counts
    content, is_error = box.run("submit_analysis", _analysis([_req("STRONG", [cid])]))
    assert is_error and "did not return" in content
    assert box.tracker.list_jobs() == []


def test_render_handles_empty_sections():
    md = render_markdown(_analysis([_req("GAP", [])]), {})
    assert "## Must-have requirements" in md and "## Evidence" not in md


def _walk(schema):
    yield schema
    for v in schema.get("properties", {}).values():
        yield from _walk(v)
    if "items" in schema:
        yield from _walk(schema["items"])


def test_tool_schemas_are_strict_compatible():
    # strict tool use needs additionalProperties: false on every object, and no numeric bounds
    for spec in TOOL_SPECS:
        assert spec["strict"] is True
        for node in _walk(spec["input_schema"]):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False, spec["name"]
            assert not {"minimum", "maximum", "minLength", "maxLength"} & node.keys(), spec["name"]
