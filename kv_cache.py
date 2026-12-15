"""KV-cache quantization sweeps.

Tests the hypothesis that KV quantization pays off only once KV reads
dominate memory traffic (long context / large batch), and that
dequantization overhead can make it a net loss at short context.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch


@dataclass
class KVResult:
    variant: str
    cache_kind: str              # "none" | "quantized-<backend>" | "k=<t>,v=<t> (-fa)"
    context_length: int
    batch_size: int
    prefill_seconds: list[float] = field(default_factory=list)
    decode_tok_per_s: list[float] = field(default_factory=list)
    peak_memory_bytes: int = 0


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def sweep_hf_quantized_cache(
    model,
    tokenizer,
    prompt: str,
    *,
    new_tokens: int = 256,
    warmup: int = 2,
    repeats: int = 5,
    cache_backend: str = "quanto",
) -> Optional[KVResult]:
    """Run generation with cache_implementation="quantized" (transformers >= ~4.46).

    Supports quanto / HQQ backends depending on the installed transformers
    version. Returns None if quantized caching is unavailable.
    """
    try:
        from transformers import QuantizedCacheConfig  # type: ignore
    except ImportError:
        return None

    try:
        qcfg = QuantizedCacheConfig(backend=cache_backend)
    except (TypeError, ValueError):
        return None

    ids = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = int(ids.input_ids.shape[1])

    for _ in range(warmup):
        _sync()
        model.generate(
            **ids,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            cache_implementation="quantized",
            quantized_cache_config=qcfg,
        )
    _sync()

    prefill: list[float] = []
    decode: list[float] = []
    for _ in range(repeats):
        # Prefill: single-token generation (prompt processing only).
        _sync()
        t0 = time.perf_counter()
        model.generate(
            **ids,
            max_new_tokens=1,
            do_sample=False,
            cache_implementation="quantized",
            quantized_cache_config=qcfg,
        )
        _sync()
        ttft = time.perf_counter() - t0

        # Full generation; decode rate excludes TTFT.
        _sync()
        t0 = time.perf_counter()
        out = model.generate(
            **ids,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            cache_implementation="quantized",
            quantized_cache_config=qcfg,
        )
        _sync()
        total = time.perf_counter() - t0

        prefill.append(ttft)
        generated = int(out.shape[1]) - input_len
        gen_time = total - ttft
        decode.append((generated - 1) / gen_time if gen_time > 0 and generated > 1 else float("nan"))

    return KVResult(
        variant="hf",
        cache_kind=f"quantized-{cache_backend}",
        context_length=input_len,
        batch_size=1,
        prefill_seconds=prefill,
        decode_tok_per_s=decode,
        peak_memory_bytes=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
    )


def sweep_llama_cpp_cache(
    binary: str,
    model_path: str,
    prompts: dict[int, str],
    *,
    n_predict: int = 256,
    cache_configs: tuple[tuple[Optional[str], Optional[str], bool], ...] = (
        (None, None, False),            # baseline
        ("q8_0", "q4_0", True),         # K Q8_0 / V Q4_0, flash attention required
        ("q4_0", "q4_0", True),         # K Q4_0 / V Q4_0
    ),
    n_threads: Optional[int] = None,
    repeats: int = 3,
) -> list[KVResult]:
    """Sweep llama.cpp KV-cache quantization across context lengths.

    ``prompts`` maps context length (tokens) to a prompt string of roughly
    that length. Returns one KVResult per (context, cache config).
    """
    from .gguf_variants import run_llama_bin

    results: list[KVResult] = []
    for ctx in sorted(prompts):
        prompt = prompts[ctx]
        for cache_k, cache_v, fa in cache_configs:
            cache_kind = "none" if cache_k is None else f"k={cache_k},v={cache_v}" + (" (-fa)" if fa else "")
            prefills: list[float] = []
            toks_per_s: list[float] = []
            load_ms: Optional[float] = None
            for _ in range(repeats):
                run = run_llama_bin(
                    binary,
                    model_path,
                    prompt,
                    n_predict=n_predict,
                    ctx_size=ctx,
                    cache_type_k=cache_k,
                    cache_type_v=cache_v,
                    flash_attention=fa,
                    n_threads=n_threads,
                )
                if run.prompt_processing_ms is not None:
                    prefills.append(run.prompt_processing_ms / 1000.0)
                if run.tokens_per_sec is not None:
                    toks_per_s.append(run.tokens_per_sec)
                load_ms = run.load_time_ms
            results.append(
                KVResult(
                    variant="gguf",
                    cache_kind=cache_kind,
                    context_length=ctx,
                    batch_size=1,
                    prefill_seconds=prefills,
                    decode_tok_per_s=toks_per_s,
                )
            )
    return results


def make_prompts_from_tokenizer(
    tokenizer,
    context_lengths: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    base_text: str | None = None,
) -> dict[int, str]:
    """Build a dict {ctx_len: prompt} with roughly ctx_len tokens each."""
    if base_text is None:
        base_text = (
            "Quantum computing leverages superposition and entanglement to "
            "perform certain computations that are intractable for classical "
            "machines. Researchers are working on error-corrected qubits and "
            "new algorithms that could transform chemistry, materials and "
            "cryptography in the coming decades. "
        )
    prompts: dict[int, str] = {}
    for ctx in context_lengths:
        # Repeat until we have enough tokens, then truncate to exactly ctx.
        pieces = []
        toks = 0
        while toks < ctx:
            pieces.append(base_text)
            toks += len(tokenizer(base_text, return_tensors="pt").input_ids[0])
        joined = tokenizer.decode(
            tokenizer("".join(pieces), return_tensors="pt").input_ids[0][:ctx]
        )
        prompts[ctx] = joined
    return prompts
