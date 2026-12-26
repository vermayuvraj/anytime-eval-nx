"""Resource guard shared by all local sweeps."""

import time, psutil, threading, os, json
from pathlib import Path
from datetime import datetime, timezone


class Monitor:
    def __init__(self, label):
        self.label = label
        self.stop = threading.Event()
        self.proc = psutil.Process()
        self.peak = 0
        self.load = []
        self.cpus = []

    def sample(self):
        psutil.cpu_percent(percpu=True)
        self.proc.cpu_percent()
        while not self.stop.wait(0.1):
            mem = self.proc.memory_info().rss
            for child in self.proc.children(recursive=True):
                try:
                    mem += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            self.peak = max(mem, self.peak)
            if self.peak > 22_000_000_000:
                print(self.label, "resource limit exceeded", flush=True)
                os._exit(93)
            self.load.append(self.proc.cpu_percent())
            self.cpus.append(psutil.cpu_percent(percpu=True))

    def __enter__(self):
        self.t = time.perf_counter()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, typ, *args):
        self.stop.set()
        self.thread.join()
        self.metrics = dict(
            label=self.label,
            utc=datetime.now(timezone.utc).isoformat(),
            runtime_sec=round(time.perf_counter() - self.t, 4),
            peak_ram_gb=round(max(self.proc.memory_info().rss, self.peak) / 1e9, 4),
            cpu_machine_pct=round(
                sum(map(sum, self.cpus)) / max(1, len(self.cpus) * psutil.cpu_count()),
                2,
            ),
            process_cores=round(sum(self.load) / max(1, len(self.load)) / 100, 2),
            samples=len(self.load),
            success=typ is None,
        )
        print(self.metrics, flush=True)
        Path("logs").mkdir(exist_ok=True)
        with open("logs/resources.jsonl", "a") as f:
            f.write(json.dumps(self.metrics) + "\n")
