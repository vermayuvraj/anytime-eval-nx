"""Record license fields declared on the public dataset cards at the data revisions."""

from pathlib import Path
import json
import time
import requests


def main():
    repos = {}
    for name in ("manifest", "external"):
        for line in Path(f"data/raw/{name}.jsonl").read_bytes().splitlines():
            entry = json.loads(line)
            url = entry["url"]
            if url.startswith("https://huggingface.co/datasets/"):
                root = url.split("/resolve/")[0]
                repos[root] = entry["rev"]
    rows = []
    for root, rev in sorted(repos.items()):
        url = root.replace("/datasets/", "/api/datasets/") + "/revision/" + rev
        metadata = {}
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=20)
                r.raise_for_status()
                metadata = r.json()
                assert metadata["sha"] == rev
                break
            except (ValueError, requests.RequestException):
                time.sleep(2 * (attempt + 1))
        card = metadata.get("cardData") or {}
        rows.append(
            dict(
                source=root,
                revision=rev,
                api=url,
                found=bool(metadata),
                license=card.get("license"),
                license_name=card.get("license_name"),
                license_link=card.get("license_link"),
            )
        )
        print(root, card.get("license"), flush=True)
        time.sleep(0.5)
    Path("docs/source_terms.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
