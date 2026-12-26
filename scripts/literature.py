"""Local reference cache. Download public arXiv versions serially. Do not redistribute PDFs."""

import requests, time, hashlib, json, sys
from pathlib import Path
from bs4 import BeautifulSoup
from pypdf import PdfReader

IDS = [
    "2606.20820v3",
    "2609.32211v1",
    "2609.32248v2",
    "2612.17256v1",
    "2611.41181v2",
    "2606.15474v1",
    "2611.30742v1",
    "2010.09686v7",
    "2006.04347v4",
]
CACHE = Path(".cache/refs")
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path("docs/references.json")


def req(url):
    for i in range(3):
        try:
            time.sleep(3.1)
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == 2:
                raise
            time.sleep(6 * (i + 1))


def collect(id):
    path = CACHE / (id + ".pdf")
    url = "https://arxiv.org/"
    if not path.exists():
        b = req(url + "pdf/" + id)
        assert b.startswith(b"%PDF")
        path.write_bytes(b)
    p = CACHE / (id + ".html")
    if not p.exists():
        p.write_bytes(req(url + "abs/" + id))
    hs = BeautifulSoup(p.read_bytes(), "html.parser")
    m = {
        k: [t["content"] for t in hs.select(f'meta[name="citation_{k}"]')]
        for k in ["title", "author", "date", "arxiv_id"]
    }
    reader = PdfReader(path)
    text = "\n\n".join(
        f"===== {i + 1} =====\n" + pg.extract_text(extraction_mode="layout")
        for i, pg in enumerate(reader.pages)
    )
    path.with_suffix(".txt").write_text(text, encoding="utf8")
    return dict(
        m,
        pages=len(reader.pages),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        url=url + "abs/" + id,
        pdf=url + "pdf/" + id,
    )


if __name__ == "__main__":
    out = json.loads(OUT.read_text(encoding="utf8")) if OUT.exists() else {}
    for id in sys.argv[1:] or IDS:
        try:
            out[id] = collect(id)
            print(id, out[id]["title"], out[id]["pages"], flush=True)
            OUT.write_text(
                json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8"
            )
        except Exception as e:
            print("failed", id, repr(e))
