"""Render the reviewed Markdown proofs as an appendix, retaining equation numbers."""

from pathlib import Path
import re

PROOFS = [
    "terminal",
    "obstruction",
    "access",
    "stakes",
    "leaderboard",
    "coupling",
    "census",
]
CITATIONS = {
    "2501.09015": "eholm",
    "2609.32248": "bbedge",
    "2009.02824": "ebh",
    "2502.08539": "ebhstop",
    "0908.2456": "drops",
}


def text_only(value):
    value = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda match: (
            match[1]
            + (
                " @" + CITATIONS[match[2].split("/")[-1].split("v")[0]] + "@"
                if "arxiv.org" in match[2]
                else ""
            )
        ),
        value,
    )
    value = value.replace("–", "--").replace("—", "---").replace("’", "'")
    value = re.sub(r"([%#&_])", r"\\\1", value)
    value = re.sub(r"\*\*(.*?)\*\*", r"\\textbf{\1}", value)
    value = re.sub(r"\*([^*\n]+)\*", r"\\emph{\1}", value)
    value = re.sub(r"\x60(.*?)\x60", r"\\texttt{\1}", value)
    value = re.sub(r"@(\w+)@", r"\\citep{\1}", value)
    return value


def render(raw):
    parts = re.split(r"(\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\])", raw, flags=re.S)
    for i, chunk in enumerate(parts):
        if i % 2:
            if chunk.startswith("$$"):
                parts[i] = r"\[" + chunk[2:-2] + r"\]"
        else:
            parts[i] = text_only(chunk)
    lines = []
    for line in "".join(parts).splitlines():
        if line.startswith(r"\#"):
            line = line.replace(r"\#", "#")
            depth = len(line.split(" ")[0])
            line = "\\" + "sub" * (depth - 1) + "section{" + line[depth:].strip() + "}"
        elif re.match(r"^\d+\. ", line):
            line = re.sub(r"^(\d+)\. ", r"\\par\\noindent\\textbf{\1.}\\enspace ", line)
        elif line.startswith("- "):
            line = r"\par\noindent\textbullet\enspace " + line[2:]
        lines.append(line)
    return "\n".join(lines)


def build():
    content = []
    for key in PROOFS:
        raw = Path("docs/proofs", key + ".md").read_text(encoding="utf8")
        content.append(render(raw))
    result = "\n\n".join(content) + "\n"
    assert result.count(r"\[") == result.count(r"\]")
    assert result.count(r"\tag{") == 14
    Path("paper/proofs.tex").write_text(result, encoding="utf8")


if __name__ == "__main__":
    build()
