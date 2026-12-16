"""Get the text of a job posting from a URL or a local file."""
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"
MAX_CHARS = 15000


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        tag.decompose()
    lines = [ln.strip() for ln in soup.get_text("\n").splitlines()]
    return "\n".join(ln for ln in lines if ln)


def fetch_posting(source: str) -> str:
    """Return posting text. `source` is a URL or a path to a .txt/.html file."""
    path = Path(source).expanduser()
    if path.exists():
        raw = path.read_text(encoding="utf-8", errors="ignore")
        text = html_to_text(raw) if path.suffix.lower() in {".html", ".htm"} else raw
    else:
        resp = httpx.get(source, headers={"User-Agent": UA}, follow_redirects=True, timeout=20)
        resp.raise_for_status()
        text = html_to_text(resp.text)
    if len(text) < 300:
        raise ValueError("Got very little text (the page may need a login, e.g. LinkedIn). "
                         "Copy the job ad into a .txt file and pass the file instead.")
    return text[:MAX_CHARS]
