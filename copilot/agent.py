"""The agent loop: the model decides which tools to call, we execute them and send back results."""
import json
import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .tools import TOOL_SPECS, Toolbox

DEFAULT_MODEL = os.environ.get("COPILOT_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You are a job-search copilot for one candidate. You help them judge job postings honestly,
track applications, and plan next steps. Today is {today}.

When asked to analyse a job posting, work in this order:
1. Get the posting text (fetch_job_posting), unless the text is already in the message.
2. Extract the requirements, split into MUST-HAVE and NICE-TO-HAVE.
3. For every requirement, call search_profile with its key technical words to find evidence.
4. Rate each requirement: STRONG (clear evidence), PARTIAL (related evidence) or GAP (none).
   Always name the source file of the evidence.
5. Give a fit score from 1 to 10 and explain it in two or three sentences.
6. List the 3 most important gaps, each with the fastest concrete way to close it.
7. Suggest up to 5 CV bullets tailored to this role.
8. Save the job (save_job) and the full analysis (write_report), then reply with a short summary.

Honesty rules, which override everything else:
- Never invent experience. CV bullets may only rephrase evidence that search_profile returned.
- If evidence is missing, say it is a gap. Do not stretch weak evidence into a strong match.
- Be direct about poor fits.
"""


@dataclass
class RunStats:
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    tools_used: list[str] = field(default_factory=list)


class Agent:
    def __init__(self, toolbox: Toolbox, client=None, model: str = DEFAULT_MODEL,
                 max_steps: int = 25, trace_path: str | Path | None = "traces.jsonl", verbose: bool = True):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.client = client
        self.toolbox = toolbox
        self.model = model
        self.max_steps = max_steps
        self.trace_path = Path(trace_path) if trace_path else None
        self.verbose = verbose
        self.messages: list[dict] = []

    def _log(self, record: dict) -> None:
        if self.trace_path:
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def ask(self, user_text: str) -> tuple[str, RunStats]:
        """Send one user message and run the tool loop until the model gives a final answer."""
        stats = RunStats()
        start = time.perf_counter()
        self.messages.append({"role": "user", "content": user_text})
        system = SYSTEM_PROMPT.format(today=date.today().isoformat())

        for _ in range(self.max_steps):
            stats.steps += 1
            resp = self.client.messages.create(model=self.model, max_tokens=8000, system=system,
                                               tools=TOOL_SPECS, messages=self.messages)
            stats.input_tokens += resp.usage.input_tokens
            stats.output_tokens += resp.usage.output_tokens
            self.messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content if b.type == "text")
                stats.seconds = time.perf_counter() - start
                self._log({"event": "final", "model": self.model, **stats.__dict__})
                return text, stats

            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                stats.tool_calls += 1
                stats.tools_used.append(block.name)
                if self.verbose:
                    preview = json.dumps(block.input, ensure_ascii=False)[:100]
                    print(f"  -> {block.name}({preview})")
                t0 = time.perf_counter()
                content, is_error = self.toolbox.run(block.name, block.input)
                self._log({"event": "tool", "name": block.name, "input": block.input,
                           "is_error": is_error, "ms": round((time.perf_counter() - t0) * 1000),
                           "output_chars": len(content)})
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": content, "is_error": is_error})
            self.messages.append({"role": "user", "content": results})

        stats.seconds = time.perf_counter() - start
        self._log({"event": "max_steps", **stats.__dict__})
        return "Stopped: reached the maximum number of steps.", stats
