"""GGUF variant support via llama.cpp binaries and/or llama-cpp-python.

llama.cpp binaries (llama-cli / llama-main) are preferred because they give
authoritative prompt-processing and generation timings. Falls back to
llama-cpp-python for baseline runs when no binary is available.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download  # comes with transformers


@dataclass
class GGUFRun:
    prompt_processing_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    generation_ms: Optional[float] = None
    generation_tokens: Optional[int] = None
    tokens_per_sec: Optional[float] = None
    load_time_ms: Optional[float] = None
    raw_output: str = ""


def _llama_cpp_bin(name: str) -> Optional[str]:
    """Locate a llama.cpp binary: LLAMA_CPP_BIN dir, PATH, or common spots."""
    env = os.getenv("LLAMA_CPP_BIN")
    if env:
        for cand in [Path(env) / name, Path(env) / (name + ".exe")]:
            if cand.exists():
                return str(cand)
    for cand in [name, name + ".exe"]:
        found = shutil.which(cand)
        if found:
            return found
    for cand in [
        Path.home() / "llama.cpp" / "bin" / name,
        Path.home() / "llama.cpp" / name,
        Path("/usr/local/bin") / name,
        Path("/opt/llama.cpp/bin") / name,
    ]:
        if cand.exists():
            return str(cand)
    return None


def download_gguf(
    repo_id: str,
    filename: str,
    *,
    cache_dir: str | os.PathLike[str] = "models/gguf",
) -> str:
    """Download a GGUF file from the Hugging Face Hub."""
    return hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=str(cache_dir))


_TIMING_RE = re.compile(
    r"(?:load time|prompt processing time|generation time)\s*=\s*([\d.]+)\s*ms"
)
_TOKENS_RE = re.compile(r"/\s*([\d]+)\s*tokens")


def run_llama_bin(
    binary: str,
    model_path: str,
    prompt: str,
    *,
    n_predict: int = 256,
    ctx_size: int = 4096,
    cache_type_k: Optional[str] = None,
    cache_type_v: Optional[str] = None,
    flash_attention: bool = False,
    n_threads: Optional[int] = None,
    temperature: float = 0.0,
    seed: int = 1,
    extra_args: Optional[list[str]] = None,
) -> GGUFRun:
    """Run a llama.cpp binary and parse its built-in timings.

    temperature=0 gives greedy decoding. KV-cache quantization flags
    (--cache-type-k / --cache-type-v) require flash attention (-fa) for V.
    """
    cmd = [
        binary,
        "-m", model_path,
        "-p", prompt,
        "-n", str(n_predict),
        "-c", str(ctx_size),
        "--temp", str(temperature),
        "--seed", str(seed),
        "--greedy",
    ]
    if cache_type_k:
        cmd += ["--cache-type-k", cache_type_k]
    if cache_type_v:
        cmd += ["--cache-type-v", cache_type_v]
    if flash_attention:
        cmd += ["-fa"]
    if n_threads:
        cmd += ["-t", str(n_threads)]
    if extra_args:
        cmd += extra_args

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = proc.stdout + "\n" + proc.stderr

    load_ms = proc_time = gen_ms = None
    prompt_toks = gen_toks = None

    m_load = re.search(r"load time\s*=\s*([\d.]+)\s*ms", output)
    m_pre = re.search(r"prompt processing time\s*=\s*([\d.]+)\s*ms\s*/\s*([\d]+)\s*tokens", output)
    m_gen = re.search(r"generation time\s*=\s*([\d.]+)\s*ms\s*/\s*([\d]+)\s*tokens", output)
    if m_load:
        load_ms = float(m_load.group(1))
    if m_pre:
        proc_time = float(m_pre.group(1))
        prompt_toks = int(m_pre.group(2))
    if m_gen:
        gen_ms = float(m_gen.group(1))
        gen_toks = int(m_gen.group(2))

    tps = None
    if gen_ms and gen_toks and gen_ms > 0:
        tps = gen_toks / (gen_ms / 1000.0)

    return GGUFRun(
        prompt_processing_ms=proc_time,
        prompt_tokens=prompt_toks,
        generation_ms=gen_ms,
        generation_tokens=gen_toks,
        tokens_per_sec=tps,
        load_time_ms=load_ms,
        raw_output=output,
    )


def run_llama_bench(
    binary: str,
    model_path: str,
    *,
    ctx_size: int = 4096,
    n_predict: int = 256,
    prompt_len: int = 512,
    warmup: int = 3,
    repeats: int = 5,
    cache_type_k: Optional[str] = None,
    cache_type_v: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
) -> str:
    """Run llama-bench and return its raw (tabular) output.

    Output parsing is version-dependent; callers should treat this as raw
    evidence and/or parse the printed table themselves.
    """
    cmd = [
        binary,
        "-m", model_path,
        "-c", str(ctx_size),
        "-n", str(n_predict),
        "-p", str(prompt_len),
        "--warmup", str(warmup),
        "--reps", str(repeats),
    ]
    if cache_type_k:
        cmd += ["--cache-type-k", cache_type_k]
    if cache_type_v:
        cmd += ["--cache-type-v", cache_type_v]
    if extra_args:
        cmd += extra_args
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.stdout + "\n" + proc.stderr


def run_llama_cpp_python(
    model_path: str,
    prompt: str,
    *,
    n_predict: int = 256,
    ctx_size: int = 4096,
    n_threads: Optional[int] = None,
    temperature: float = 0.0,
    seed: int = 1,
    **kwargs,
) -> dict:
    """Baseline GGUF run via llama-cpp-python (no KV-type flags supported here)."""
    try:
        from llama_cpp import Llama  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "llama-cpp-python is required for the Python GGUF backend: "
            "pip install llama-cpp-python"
        ) from exc

    llm = Llama(
        model_path=model_path,
        n_ctx=ctx_size,
        n_threads=n_threads,
        seed=seed,
        verbose=False,
    )
    import time

    t0 = time.perf_counter()
    out = llm(prompt, max_tokens=n_predict, temperature=temperature, seed=seed)
    total = time.perf_counter() - t0

    gen_tokens = out["usage"]["completion_tokens"]
    return {
        "tokens_per_sec": gen_tokens / total if total > 0 else None,
        "total_seconds": total,
        "completion_tokens": gen_tokens,
        "prompt_tokens": out["usage"]["prompt_tokens"],
        "raw": out,
    }
