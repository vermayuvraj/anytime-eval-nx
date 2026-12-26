"""All two-level files from the pinned public RewardBench tree, without score filtering."""

from fetch_data import meta, hfjob, batch


def main():
    m = meta("allenai/reward-bench-results", "96302cc604e4f257dc526272c803c4eff27e3469")
    fs = sorted(
        (
            f
            for f in m["siblings"]
            if f["rfilename"].startswith("eval-set-scores/")
            and f["rfilename"].endswith(".json")
            and f["rfilename"].count("/") == 2
        ),
        key=lambda f: f["rfilename"],
    )
    jobs = [
        hfjob(m, f, "reward/" + f["rfilename"].split("/", 1)[1].replace("/", "__"))
        for f in fs
    ]
    assert sum(j["bytes"] for j in jobs) < 1_500_000_000
    batch(jobs, 4, optional=True)


if __name__ == "__main__":
    main()
