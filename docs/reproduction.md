# Reproducing the benchmark study

The [tested revision](https://github.com/vermayuvraj/anytime-eval-nx/tree/d8a4afffb0aab332722f4dba482fd4de0733e3ad) regenerated **28 Parquet files and 1,686 simulation archives byte for byte** in a fresh checkout. The [run record](reproduction.json) includes all 32 stage times. The [SHA-256 manifest](result_files.sha256) lists the 1,714 matched files.

## Run the checks

Use a new virtual environment and start in the repository root. The comparison tool is included on the current main branch. It uses the Python standard library.

```sh
python -m pip install -e ".[figures]"
python reproduce_all.py
python scripts/compare_release.py
```

This quick check reads the released aggregates, regenerates six plots and compares the plotted files and summary values. It does not recreate the underlying experiments. With cached dependencies, the editable install and demo took 31.3 seconds on the test machine.

To reconstruct the experiments, allow several gigabytes of disk space and time to download the [pinned inputs](data.md) from their original hosts. Check the [source terms](source_terms.json) for your intended use.

```sh
python -m pip install -r requirements.txt
python reproduce_all.py --full
python scripts/compare_release.py --full
```

The pipeline resumes existing batches. Start with a fresh checkout to test all generators. For the original Windows environment, use Python 3.12.16 and install [the pinned versions](../requirements-lock-win.txt) in place of `requirements.txt`. The comparison tool can also check an earlier checkout that lacks the tool. Run `python scripts/compare_release.py --full --root /path/to/rebuilt/checkout` from the current main branch. A missing file, a changed estimate or a mismatched digest results in a nonzero exit code.

## What was checked

The test used a separate environment and an anonymous HTTPS clone on the original Windows workstation with an Intel Core i7-14700 and 24 workers. The only inputs copied into the clone were 2,631 checksum-verified raw files totalling 2,098,400,977 bytes. No simulation files were copied. The tracked synthetic calibration archive was regenerated. The run tested reconstruction with the original inputs available locally. It did not test the continuing availability of all external hosts.

| Check | Outcome |
| --- | --- |
| Full pipeline | 32 stages, 109 tests and 35 independent checks passed |
| Process memory | Peak observed working set of 4.19 GB including subprocesses |
| Stage durations | 4,097 seconds in total, about 68 minutes excluding input staging and downloads |
| Raw-derived data and simulation files | All 1,714 SHA-256 digests matched |
| Aggregate outputs | 33 CSV files matched after normalizing line endings and six JSON records matched after parsing |
| Reported results | All 35 non-timing headline values and nine panel rows matched |
| Figures | All six PNG digests matched |
| Timing experiment | Identical score totals and decision times in units of paid items on all four calls |

The 100,000-item, 20-system CPU benchmark is recorded separately. Its first call took 1.183 seconds in the original run and 1.492 seconds in the rebuild. Median warm times were 0.785 and 0.336 seconds respectively. These measurements describe those executions. The manifest omits the benchmark archive because it contains elapsed seconds. It also omits superseded diagnostic outputs retained in the research history.

## Interpreting a difference

The [comparison script](../scripts/compare_release.py) compares a normalized summary and the six PNG hashes. With `--full`, it additionally checks each file in the manifest. The larger study verifier in [verify_claims.py](../scripts/verify_claims.py) separately recomputes results from trial records. The normalized summary consists of the headline number map with the two timing fields removed, followed by the panel rows, encoded as a compact JSON array with sorted object keys.

A changed compression library, font, processor or package version can affect exact bytes. Check the environment and inspect any difference in numerical values or decisions separately. These results establish reproducibility on the measured setup. They do not establish external replication, independent peer review or performance in a live agent deployment.
