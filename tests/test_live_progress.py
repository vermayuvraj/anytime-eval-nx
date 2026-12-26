"""The monitor should count actual checks and avoid fabricated completion times."""

import time
import json

import live
from live_verify import estimate, CHECKS


def test_time_estimator():
    assert estimate([], []) is None
    assert estimate([], [1.0, 2.0, 3.0]) is None
    assert estimate([], [1.0, 1.0, 1.0, 1.0]) == CHECKS - 4
    durations = [1.0] * CHECKS
    durations[20] = 30.0
    assert estimate([durations], [1.0] * 20) == CHECKS - 20 + 29
    assert estimate([durations], [1.0] * 21) == CHECKS - 21
    assert estimate([durations], [1.0] * CHECKS) == 0


def test_running_and_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "STATUS", tmp_path / "live.tmp")
    t = time.time() - 12
    live.publish("Test", 2, 4, "current", t, 60, events=["one", "two"])
    job = live.status()["job"]
    assert job["state"] == "running" and 11 <= job["elapsed"] <= 14
    assert job["eta"] <= 60 and job["rss"] > 0
    live.publish("Test", 4, 4, "done", t, 0, state="complete")
    assert live.status()["job"]["state"] == "complete"
    live.publish("Test", 1, 4, "running", t, 50)
    d = json.loads(live.STATUS.read_bytes())
    d["created"] -= 30
    live.STATUS.write_text(json.dumps(d))
    assert live.status()["job"]["state"] == "interrupted"
    assert live.status()["job"]["eta"] is None
