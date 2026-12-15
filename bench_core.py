"""Measurement core: load time, memory, TTFT and decode tokens/sec.

Follows the QuantBench blueprint: greedy decoding, identical prompts,
CUDA synchronization around every timer, median over repeated runs.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_bytes() -> int:
    """Peak memory allocated so far (CUDA), or process RSS fallback (CPU)."""
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    try:
        import resource
        import sys

        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux: ru_maxrss is in kilobytes; macOS: already bytes.
        return int(ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024)
    except Exception:
        return 0


@dataclass
class TimingResult:
    ttft_seconds: list[float] = field(default_factory=list)
    decode_tok_per_s: list[float] = field(default_factory=list)
    load_seconds: float = 0.0
    peak_memory_bytes: int = 0
    size_on_disk_bytes: int | None = None

    @property
    def ttft_median(self) -> float:
        return statistics.median(self.ttft_seconds) if self.ttft_seconds else float("nan")

    @property
    def ttft_p90(self) -> float:
        return _percentile(self.ttft_seconds, 90) if self.ttft_seconds else float("nan")

    @property
    def decode_tok_per_s_median(self) -> float:
        return statistics.median(self.decode_tok_per_s) if self.decode_tok_per_s else float("nan")

    @property
    def decode_tok_per_s_p90(self) -> float:
        return _percentile(self.decode_tok_per_s, 90) if self.decode_tok_per_s else float("nan")


def _percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * (q / 100)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def measure_load(loader: Callable[[], tuple[Any, Any]], *, reset_memory: bool = True):
    """Time a model load and return ((model, tok), load_s, peak_bytes)."""
    if reset_memory:
        reset_peak_memory()
    sync()
    t0 = time.perf_counter()
    model, tok = loader()
    sync()
    load_s = time.perf_counter() - t0
    return (model, tok), load_s, peak_memory_bytes()


def bench_generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    new_tokens: int = 256,
    warmup: int = 3,
    repeats: int = 10,
) -> TimingResult:
    """Measure TTFT and decode throughput per the blueprint.

    TTFT: time to generate the first token (max_new_tokens=1).
    Decode tok/s: (generated - 1) / (total_time - TTFT), greedy.
    """
    ids = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = int(ids.input_ids.shape[1])

    for _ in range(warmup):
        sync()
        model.generate(
            **ids,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
        )
    sync()

    ttfts: list[float] = []
    toks_per_s: list[float] = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        model.generate(**ids, max_new_tokens=1, do_sample=False)
        sync()
        ttft = time.perf_counter() - t0

        sync()
        t0 = time.perf_counter()
        out = model.generate(
            **ids,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
        )
        sync()
        total = time.perf_counter() - t0

        ttfts.append(ttft)
        generated = int(out.shape[1]) - input_len
        gen_time = total - ttft
        toks_per_s.append((generated - 1) / gen_time if gen_time > 0 and generated > 1 else float("nan"))

    return TimingResult(
        ttft_seconds=ttfts,
        decode_tok_per_s=toks_per_s,
        peak_memory_bytes=peak_memory_bytes(),
    )
