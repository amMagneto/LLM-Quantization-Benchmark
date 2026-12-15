"""Result aggregation: JSONL + CSV storage and loading."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BenchRecord:
    variant: str
    family: str
    kind: str
    model_id: str
    bits: int | None = None
    size_on_disk_bytes: int | None = None
    size_on_disk_gb: float | None = None
    load_seconds: float | None = None
    peak_memory_bytes: int | None = None
    peak_memory_gb: float | None = None
    ttft_seconds: float | None = None
    decode_tok_per_s: float | None = None
    perplexity_wikitext2: float | None = None
    kl_divergence_nats: float | None = None
    hellaswag_acc: float | None = None
    arc_easy_acc: float | None = None
    gsm8k_acc: float | None = None
    notes: str = ""
    hardware: dict | None = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Helpful derived columns for plotting.
        if d["size_on_disk_bytes"]:
            d["size_on_disk_gb"] = d["size_on_disk_bytes"] / (1024 ** 3)
        if d["peak_memory_bytes"]:
            d["peak_memory_gb"] = d["peak_memory_bytes"] / (1024 ** 3)
        return d


class ResultsStore:
    def __init__(self, directory: str | os.PathLike[str] = "results"):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.dir / "results.jsonl"
        self.csv = self.dir / "results.csv"

    def append(self, record: BenchRecord) -> None:
        with self.jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), default=float) + "\n")
        self._rewrite_csv()

    def _rewrite_csv(self) -> None:
        rows = self.load_all()
        if not rows:
            return
        fields = list(rows[0].keys())
        with self.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def load_all(self) -> list[dict[str, Any]]:
        if not self.jsonl.exists():
            return []
        out: list[dict[str, Any]] = []
        with self.jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out
