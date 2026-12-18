# job-copilot

An LLM agent that reads a job posting, checks every requirement against my own documents (CV, project READMEs, notes) and writes a fit report: what I can show, what is only partial, and which gaps matter most. It also keeps a small application tracker, so it can answer questions like "what should I follow up on this week?".

I built it because I was doing this by hand for every application, and I wanted to see how far a small, hand-written tool loop gets before a framework is needed.

## How it works

```
job posting (URL or file)
        │
        ▼
 ┌──────────────┐   tool calls    ┌──────────────────────────────────────────┐
 │  LLM agent   │ ──────────────▶ │ fetch_job_posting   search_profile       │
 │  (tool loop) │ ◀────────────── │ submit_analysis     save_job             │
 └──────────────┘   tool results  │ update_job_status   list_jobs            │
        │                         └──────────────────────────────────────────┘
        ▼                              │              │               │
  report (.md + .json)          profile/ (BM25)   checks in code   jobs.db (SQLite)
```

1. `fetch_job_posting` loads the posting (URL or local file) and wraps it as untrusted text.
2. The model splits it into must-have and nice-to-have requirements and calls `search_profile` (BM25 over `profile/`) for each one. Every hit carries a chunk id such as `cv.tex#3`.
3. It rates each requirement STRONG, PARTIAL or GAP and calls `submit_analysis` with structured JSON: ratings, cited chunk ids, fit score, top gaps and CV bullets.
4. Code checks the analysis before accepting it. If a check fails, the errors go back to the model as a tool error and it resubmits.
5. Code renders the Markdown report, saves a JSON copy and records the job in SQLite.

The loop is written directly against the Anthropic Messages API, with no agent framework, so every step, stop reason and failure path is visible and testable.

## Checks and guardrails

| Risk | What the code does |
|---|---|
| Invented evidence | STRONG and PARTIAL must cite chunk ids, and every cited id must have been returned by `search_profile` in this run. A GAP cites nothing. CV bullets must cite evidence. |
| Malformed tool input | All tools use strict JSON schemas (`strict: true`, no extra fields). Range limits are checked in Python. |
| Truncated or refused replies | `max_tokens` is treated as truncation (its tool calls are never run), `refusal` is reported with its category, and API errors stop the run cleanly. Failed turns are rolled back from the history. |
| Runaway loops | A step limit ends the run with status `max_steps`. |
| Prompt injection in postings | Local files only from allowed folders (resolved through `..` and symlinks, text and HTML suffixes only). A URL is fetched only if the user wrote it in the message for that run, so a link inside a posting can't be used for data exfiltration. It must be http(s) to a public IP, and each redirect hop is checked again. Posting text is wrapped in `<untrusted_posting>` tags, and the system prompt says to treat it as data. |
| Debugging | Every model call and tool call is written to `traces.jsonl` with a run id, latency, tokens, cache tokens and error flags. |

## Evaluation

`copilot eval` runs the agent several times on labelled postings and scores the submitted analysis against gold labels.

- **Labels:** one TOML file per posting with the listed requirements, keywords and my own rating of each (format in [`evals/example-label.toml`](evals/example-label.toml)). The real labels are a personal self-assessment and stay git-ignored.
- **Matching:** an agent requirement is matched to a gold requirement by keywords when exactly one keyword hit exists. Otherwise a small model (Haiku, structured output) decides. The model also judges the keyword matches, and its agreement with them is reported as the matcher's reliability.
- **Metrics:** recall (gold requirements the agent found), precision (agent requirements that match a gold one), rating agreement, over- and under-rating, first-try acceptance by the checks, cost, time and steps.

Results on 4 postings (two software, two optimisation/simulation roles), 3 runs each:

| | Haiku 5.5 | Sonnet 5.5 | Haiku 5.5, cached |
|---|---|---|---|
| Completed runs | 12/12 | 12/12 | 12/12 |
| Recall | 100% | 98% | 100% |
| Precision | 82% | 84% | 82% |
| Rating agreement | 54% | 49% | 53% |
| Over-rating | 33% | 35% | 36% |
| Accepted on first submit | 12/12 | 12/12 | 11/12 |
| Cost per run | $0.008 | $0.119 | $0.005 |
| Time per run | 29 s | 35 s | 31 s |

Run-to-run spread on agreement and over-rating is about ±16-18 points. Matcher agreement was 99-100%. Summaries: [`results/`](results/).

**Reading the results:**
- Finding the requirements works: recall is 98-100% on both models.
- Rating them is the hard part. About a third of ratings are higher than my label. Part of this is the agent's bias towards STRONG on soft items. Part of it is that the labels are my own honest self-assessment, and the documents sometimes show more evidence than I would claim. The eval measures the gap between the two; it does not decide which one is right.
- Sonnet costs 15 times more than Haiku and is not better on this task, so Haiku is the sensible choice here.

## Prompt caching

Each step of the loop resends the same tools and system prompt plus a growing history. One cache breakpoint sits after the system prompt (static for the whole run), and top-level automatic caching moves a second one to the end of the history, so each step reuses the previous one. `--no-cache` turns it off.

On the same Haiku eval, 64% of the ~43K input tokens per run were cache reads, and cost per run fell from $0.0076 to $0.0055. The rest of the input is cache writes (1.25x price) as the history grows, and output tokens are not affected, which is why the saving is about 30% rather than 90%. Latency did not change at this prompt size.

## Design decisions

- **BM25, not embeddings.** The corpus is a few dozen chunks, BM25 runs instantly on a CPU, and every hit is explainable through the words that matched. BM25Plus is used because plain BM25 gives zero weight to words that appear in half the chunks, which hid real matches in such a small corpus.
- **Structured submission instead of free Markdown.** The model submits JSON with chunk ids and code renders the report, so grounding can be checked and the eval can read the result directly.
- **Tool errors go back to the model** (`is_error: true`) instead of crashing the loop, so it can recover, for example by resubmitting after a failed check.
- **Fit score from a formula in the eval.** Must-haves count double, STRONG = 1, PARTIAL = 0.5, GAP = 0, scaled to 1-10, so the gold score follows from the labels instead of a guess.

## Setup

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...
cp -r profile.example profile           # then add your CV and notes to profile/
```

`profile/`, `postings/`, `jobs.db`, `reports/`, `traces.jsonl`, `evals/labels/` and `evals/runs/` are git-ignored because they contain personal data.

The model defaults to `claude-sonnet-5-5`; set `COPILOT_MODEL=claude-haiku-5-5` for the cheaper model.

## Usage

```bash
copilot analyze postings/acme-gpu.txt            # or a URL
copilot jobs                                     # list tracked jobs
copilot status 3 applied --note "sent CV"        # update a job
copilot chat                                     # e.g. "what is due this week?"
copilot eval --models claude-haiku-5-5 claude-sonnet-5-5 --repeats 3
copilot eval --check                             # validate labels, run nothing
```

`analyze` exits with code 1 if the run fails or no analysis is accepted.

## Tests

```bash
pytest -q && ruff check .
```

The agent loop, checks, fetch rules and eval scoring are tested with fake clients that replay scripted model responses, so the tests need no API key and cost nothing. CI runs them on Python 3.11 and 3.12.

## Limits and next steps

- 4 labelled postings and one labeller: enough to compare models and catch regressions, not to claim accuracy in general.
- The over-rating on soft requirements is the next thing to fix, in the prompt or with a second check.
- Possible extensions: hybrid BM25 + embedding retrieval, the same agent in LangGraph for comparison, and a local model (Ollama) for quality, latency and tokens/s against the API.
