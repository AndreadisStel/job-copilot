"""Retrieval over my own documents (CV, project READMEs, notes) with BM25.

BM25 is lexical: it scores chunks by overlapping words, weighted by how rare they are.
No embedding model is needed, it runs instantly on a CPU, and every hit is explainable
(you can see which words matched). Good enough for a few hundred chunks of my own text.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Plus

SUFFIXES = {".md", ".txt", ".tex"}
TOKEN_RE = re.compile(r"[a-z0-9+#]+")


@dataclass
class Chunk:
    source: str
    text: str
    id: str = ""  # "<file>#<n>", e.g. "cv.tex#3": what the agent cites as evidence


def _clean_latex(text: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)                      # comments
    text = text.replace("\\&", "&").replace("\\%", "%")
    text = re.sub(r"\\(textbf|textit|emph|href\{[^}]*\})\{([^}]*)\}", r" \2", text)
    text = re.sub(r"\\item\s*", "- ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", text)  # other commands
    text = text.replace("{", " ").replace("}", " ").replace("\\\\", "\n")
    return re.sub(r"[ \t]+", " ", text)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _split_long(para: str, max_chars: int) -> list[str]:
    """Split an over-long paragraph at line breaks (CV entries are often one long block)."""
    if len(para) <= max_chars:
        return [para]
    out, buf = [], ""
    for line in para.splitlines():
        if buf and len(buf) + len(line) > max_chars:
            out.append(buf)
            buf = ""
        buf = f"{buf}\n{line}" if buf else line
    return out + ([buf] if buf else [])


def chunk_text(text: str, source: str, max_chars: int = 600) -> list[Chunk]:
    """Split on blank lines (and long paragraphs at line breaks), then pack into chunks."""
    paras = [q for p in re.split(r"\n\s*\n", text) if p.strip()
             for q in _split_long(p.strip(), max_chars)]
    chunks, buf = [], ""
    for p in paras:
        if buf and len(buf) + len(p) > max_chars:
            chunks.append(Chunk(source, buf))
            buf = ""
        buf = f"{buf}\n\n{p}" if buf else p
    if buf:
        chunks.append(Chunk(source, buf))
    return chunks


class Profile:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.chunks: list[Chunk] = []
        for path in sorted(self.folder.rglob("*")):
            if path.suffix.lower() not in SUFFIXES or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if path.suffix.lower() == ".tex":
                text = _clean_latex(text)
            source = str(path.relative_to(self.folder))
            for n, chunk in enumerate(chunk_text(text, source), start=1):
                chunk.id = f"{source}#{n}"
                self.chunks.append(chunk)
        tokens = [tokenize(c.text) for c in self.chunks]
        self._token_sets = [set(t) for t in tokens]
        # BM25Plus keeps term weights positive even in a tiny corpus (BM25Okapi gives a weight of
        # zero to a word that appears in half of the chunks, which hides real matches).
        self._bm25 = BM25Plus(tokens) if self.chunks else None

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not self._bm25:
            return []
        q = tokenize(query)
        scores = self._bm25.get_scores(q)
        # only chunks that share at least one word with the query count as evidence
        matching = [i for i in range(len(scores)) if self._token_sets[i] & set(q)]
        ranked = sorted(matching, key=lambda i: scores[i], reverse=True)[:k]
        return [{"id": self.chunks[i].id, "source": self.chunks[i].source,
                 "score": round(float(scores[i]), 2), "text": self.chunks[i].text} for i in ranked]
