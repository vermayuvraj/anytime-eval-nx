"""A prespecified mix of archived Open LLM Leaderboard model families and sizes."""

from fetch_data import batch, meta, hfjob, fetch, LOG, cf
import re, json, collections

NAMES = """facebook__opt-125m
gpt2
EleutherAI__pythia-410m
EleutherAI__pythia-1.4b
EleutherAI__pythia-12b-deduped
EleutherAI__gpt-j-6b
tiiuae__falcon-7b
tiiuae__falcon-40b
mosaicml__mpt-7b
mosaicml__mpt-30b
meta-llama__Llama-2-7b-hf
meta-llama__Llama-2-13b-hf
meta-llama__Llama-2-70b-hf
meta-llama__Meta-Llama-3-8B
meta-llama__Meta-Llama-3-8B-Instruct
meta-llama__Meta-Llama-3-70B
meta-llama__Meta-Llama-3-70B-Instruct
mistralai__Mistral-7B-v0.1
mistralai__Mistral-7B-Instruct-v0.2
mistralai__Mixtral-8x7B-v0.1
mistralai__Mixtral-8x7B-Instruct-v0.1
mistralai__Mixtral-8x22B-Instruct-v0.1
01-ai__Yi-6B
01-ai__Yi-34B
google__gemma-2b
google__gemma-7b
microsoft__phi-2
microsoft__Phi-3-mini-4k-instruct
Qwen__Qwen1.5-1.8B
Qwen__Qwen1.5-7B
Qwen__Qwen1.5-72B
Qwen__Qwen2-72B
deepseek-ai__deepseek-llm-67b-base
HuggingFaceH4__zephyr-7b-beta""".splitlines()


def files(name):
    m = meta("open-llm-leaderboard-old/details_" + name)
    groups = collections.defaultdict(dict)
    for f in m["siblings"]:
        match = re.search(r"\|hendrycksTest-([\w_]+)\|5_", f["rfilename"])
        if match and f["rfilename"].endswith(".parquet"):
            groups[f["rfilename"].split("/")[0]][match[1]] = f
    dates = [d for d in groups if len(groups[d]) == 57]
    if not dates:
        print("incomplete", name, [(k, len(v)) for k, v in groups.items()])
        return []
    g = groups[max(dates)]
    return [hfjob(m, g[s], "mmlu/" + name + "/" + s + ".parquet") for s in sorted(g)]


def main():
    url = "https://huggingface.co/api/datasets?author=open-llm-leaderboard&gated=false&limit=1000"
    open_ids = [d["id"] for d in json.loads(fetch(url))]
    (LOG / "access.json").write_text(
        json.dumps(
            dict(
                ungated_query=url,
                ungated_ids=open_ids,
                decision="Use open-llm-leaderboard-old, historical five-shot MMLU details. Skip gated current release.",
            ),
            indent=2,
        )
    )
    with cf.ThreadPoolExecutor(4) as pool:
        jobs = [j for group in pool.map(files, NAMES) for j in group]
    size = sum(j["bytes"] for j in jobs)
    print("archived MMLU files, bytes", len(jobs), size)
    assert 25 * 57 <= len(jobs) <= 50 * 57 and size < 3_000_000_000
    batch(jobs, 6)


if __name__ == "__main__":
    main()
