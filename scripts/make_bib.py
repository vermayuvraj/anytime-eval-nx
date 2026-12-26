"""Build the bibliography from archived arXiv metadata, with pinned versions."""

from pathlib import Path
import json
import hashlib

KEYS = (
    "celeus rankcs bbedge depth branch drift transport betting wor forecasters "
    "weighted clusters eholm ebhstop ebh stratified pooled wild drops "
    "reward swe mmlu bigcode pace corruption gateaudit lindon atlas"
).split()


def render():
    records = json.loads(Path("docs/references.json").read_bytes())
    assert len(records) == len(KEYS)
    out = []
    for key, (version, data) in zip(KEYS, records.items(), strict=True):
        path = Path(".cache/refs") / (version + ".pdf")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == data["sha256"]
        assert version.startswith(data["arxiv_id"][0] + "v")
        title = data["title"][0].replace("$e$", "e")
        author = " and ".join(data["author"])
        year = data["date"][0][:4]
        entry = (
            f"@misc{{{key},\n  author = {{{author}}},\n  title = {{{{{title}}}}},\n"
            f"  year = {{{year}}},\n  howpublished = {{arXiv:{version}}},\n"
            f"  url = {{{data['url']}}}\n}}"
        )
        out.append(entry)
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    Path("paper/references.bib").write_text(render(), encoding="utf8")
