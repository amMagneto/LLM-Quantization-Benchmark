"""Command-line entry point for QuantBench.

Examples
--------
# CPU-only machine: run the GGUF llama.cpp variants (needs a llama.cpp binary
# on PATH or LLAMA_CPP_BIN set, or llama-cpp-python).
python -m quantbench.run --variants gguf --gguf-repo bartowski/Qwen2.5-1.5B-Instruct-GGUF

# CUDA machine: run everything.
python -m quantbench.run --variants all --lm-eval --kl

# Quick smoke test.
python -m quantbench.run --variants fp16,bnb-nf4,gguf-q4_k_m --quick
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import torch

from .bench_core import TimingResult, bench_generate, measure_load, sync
from .config import (
    DEFAULT_MODEL_ID,
    DEFAULT_NEW_TOKENS,
    DEFAULT_PROMPT_LENGTHS,
    DEFAULT_REPEATS,
    DEFAULT_WARMUP,
    VARIANT_GROUPS,
    detect_hardware,
    model_id_for,
    variant,
)
from .gguf_variants import _llama_cpp_bin, download_gguf, run_llama_bin
from .hf_variants import hf_local_size, load_hf
from .kv_cache import make_prompts_from_tokenizer, sweep_llama_cpp_cache
from .plots import plot_all
from .quality import (
    extract_lm_eval_acc,
    kl_divergence_vs_fp16,
    run_lm_eval,
    wiki_text2_perplexity,
)
from .results import BenchRecord, ResultsStore


def resolve_variants(names: list[str]) -> list[str]:
    out: list[str] = []
    for n in names:
        n = n.strip()
        if n in VARIANT_GROUPS:
            out.extend(VARIANT_GROUPS[n])
        else:
            out.append(n)
    seen: set[str] = set()
    uniq: list[str] = []
    for n in out:
        if n not in seen:
            uniq.append(n)
            seen.add(n)
    return uniq


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="QuantBench: LLM quantization benchmarking harness")
    parser.add_argument("--variants", default="all",
                        help='Comma-separated variant names or groups (all, hf, gguf, weight_only)')
    parser.add_argument("--model", default=os.getenv("QUANTBENCH_MODEL", DEFAULT_MODEL_ID),
                        help="HF model id used by base / HF variants")
    parser.add_argument("--gguf-repo", default=None,
                        help="HF repo hosting GGUF files (defaults to QUANTBENCH_GGUF_REPO or bartowski ...-GGUF)")
    parser.add_argument("--prompt-lengths", default=",".join(map(str, DEFAULT_PROMPT_LENGTHS)),
                        help="Comma-separated prompt token lengths")
    parser.add_argument("--new-tokens", type=int, default=DEFAULT_NEW_TOKENS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--plots-dir", default="plots")
    parser.add_argument("--skip-quality", action="store_true")
    parser.add_argument("--skip-kv", action="store_true")
    parser.add_argument("--lm-eval", action="store_true",
                        help="run lm-evaluation-harness (HellaSwag, ARC-Easy, GSM8K)")
    parser.add_argument("--kl", action="store_true",
                        help="KL divergence of logits vs FP16 (slow)")
    parser.add_argument("--quick", action="store_true",
                        help="fewer quality examples / smaller limits")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)

    hw = detect_hardware()
    use_cuda = hw.cuda if args.device == "auto" else (args.device == "cuda")
    print(f"Hardware: cuda={hw.cuda} ({hw.device_name}), CPUs={hw.cpu_count}, RAM={hw.ram_gb} GB")
    if not use_cuda:
        print("NOTE: CPU-only run. HF bitsandbytes/GPTQ/AWQ variants will be skipped.")

    variant_names = resolve_variants(args.variants.split(","))
    prompt_lengths = tuple(int(x) for x in args.prompt_lengths.split(",") if x.strip())

    store = ResultsStore(args.results_dir)

    # Tokenizer used to build fixed-length prompts and for the KV prompt builder.
    tok_for_prompts = None
    try:
        from transformers import AutoTokenizer
        tok_for_prompts = AutoTokenizer.from_pretrained(args.model)
    except Exception as exc:
        print(f"WARNING: could not load tokenizer for prompt construction: {exc}")
    prompts = {}
    if tok_for_prompts:
        prompts = make_prompts_from_tokenizer(tok_for_prompts, prompt_lengths)
    else:
        base = "Quantum computing leverages superposition and entanglement. " * 200
        for L in prompt_lengths:
            prompts[L] = (base * (L // len(base) + 2))[: max(L * 6, 50)]

    base_model = None  # FP16 reference for KL divergence
    kl_texts = None
    if args.kl and not args.skip_quality:
        kl_texts = [
            "The capital of France is Paris.",
            "Quantum computing uses qubits instead of classical bits.",
            "The quick brown fox jumps over the lazy dog.",
            "def quicksort(arr): if len(arr) <= 1: return arr",
            "In machine learning, overfitting occurs when the model memorizes noise.",
        ] * 6

    needs_cuda_kinds = {"bitsandbytes-INT8", "bitsandbytes-NF4", "GPTQ-4bit", "AWQ-4bit"}

    for name in variant_names:
        v = variant(name)
        print(f"\n=== {name} ({v.kind}) ===")

        if v.family == "hf" and v.kind in needs_cuda_kinds and not use_cuda:
            print("  SKIP: requires CUDA")
            continue

        def make_loader():
            if v.family == "hf":
                return load_hf(model_id_for(v), **v.loader_kwargs)
            if v.family.startswith("gguf"):
                repo = v.gguf_repo or args.gguf_repo or os.getenv("QUANTBENCH_GGUF_REPO")
                if not repo:
                    raise ValueError(f"no GGUF repo for {name}; pass --gguf-repo")
                path = download_gguf(repo, v.gguf_filename)

                def _load():
                    bin_path = _llama_cpp_bin("llama-cli") or _llama_cpp_bin("llama-main")
                    if bin_path:
                        return ("bin", bin_path, path)
                    from .gguf_variants import run_llama_cpp_python
                    return ("python", path, None)
                return _load()
            raise ValueError(f"unknown family {v.family}")

        loaded, load_s, peak_load = measure_load(make_loader)

        size_bytes = None
        if v.family == "hf":
            size_bytes = hf_local_size(model_id_for(v))
        else:
            size_bytes = os.path.getsize(loaded[2])

        model_ref = tok_ref = None
        timing = None

        if v.family == "hf":
            model_ref, tok_ref = loaded
            all_ttft: list[float] = []
            all_tps: list[float] = []
            last_res = None
            for L in prompt_lengths:
                last_res = bench_generate(
                    model_ref, tok_ref, prompts[L],
                    new_tokens=args.new_tokens,
                    warmup=args.warmup, repeats=args.repeats,
                )
                all_ttft.extend(last_res.ttft_seconds)
                all_tps.extend(last_res.decode_tok_per_s)
            timing = TimingResult(
                ttft_seconds=all_ttft,
                decode_tok_per_s=all_tps,
                load_seconds=load_s,
                peak_memory_bytes=last_res.peak_memory_bytes if last_res else peak_load,
                size_on_disk_bytes=size_bytes,
            )
        else:
            kind, bin_path, gguf_path = loaded
            from .gguf_variants import run_llama_cpp_python

            ttft_vals: list[float] = []
            tps_vals: list[float] = []
            for L in prompt_lengths:
                if kind == "bin":
                    run = run_llama_bin(
                        bin_path, gguf_path, prompts[L],
                        n_predict=args.new_tokens,
                        ctx_size=max(L, 2048),
                        n_threads=hw.cpu_count or 1,
                    )
                    if run.prompt_processing_ms is not None:
                        ttft_vals.append(run.prompt_processing_ms / 1000.0)
                    if run.tokens_per_sec is not None:
                        tps_vals.append(run.tokens_per_sec)
                else:
                    res = run_llama_cpp_python(
                        gguf_path, prompts[L],
                        n_predict=args.new_tokens,
                        ctx_size=max(L, 2048),
                        n_threads=hw.cpu_count or 1,
                    )
                    # Approximate TTFT as total / (1 + completion) — rough on CPU.
                    ttft_vals.append(res["total_seconds"] / (1 + res["completion_tokens"]))
                    if res["tokens_per_sec"] is not None:
                        tps_vals.append(res["tokens_per_sec"])
            timing = TimingResult(
                ttft_seconds=ttft_vals,
                decode_tok_per_s=tps_vals,
                load_seconds=load_s,
                peak_memory_bytes=peak_load,
                size_on_disk_bytes=size_bytes,
            )

        # ---- quality ----
        ppl = kl = hellaswag = arc = gsm8k = None
        if not args.skip_quality and model_ref is not None:
            print("  WikiText-2 perplexity (may be slow on CPU) ...")
            ppl = wiki_text2_perplexity(model_ref, tok_ref)
            if args.kl and base_model is not None and kl_texts:
                kl = kl_divergence_vs_fp16(base_model, model_ref, tok_ref, kl_texts)
            if args.lm_eval:
                if not use_cuda:
                    print("  SKIP lm-eval: too slow on CPU (use --device cuda or run on GPU)")
                else:
                    mid = model_id_for(v)
                    extra = ""
                    if v.kind == "bitsandbytes-INT8":
                        extra = ",load_in_8bit=True"
                    elif v.kind == "bitsandbytes-NF4":
                        extra = ",load_in_4bit=True,bnb_4bit_quant_type=nf4,bnb_4bit_use_double_quant=True"
                    res = run_lm_eval(
                        "hf", f"pretrained={mid}{extra}",
                        limit=50 if args.quick else None,
                        device="cuda",
                    )
                    hellaswag = extract_lm_eval_acc(res, "hellaswag")
                    arc = extract_lm_eval_acc(res, "arc_easy")
                    gsm8k = extract_lm_eval_acc(res, "gsm8k")

        peak_mem = timing.peak_memory_bytes or peak_load
        record = BenchRecord(
            variant=name,
            family=v.family,
            kind=v.kind,
            model_id=model_id_for(v),
            bits=v.bits,
            size_on_disk_bytes=size_bytes,
            load_seconds=timing.load_seconds or load_s,
            peak_memory_bytes=peak_mem,
            ttft_seconds=statistics.median(timing.ttft_seconds) if timing.ttft_seconds else None,
            decode_tok_per_s=statistics.median(timing.decode_tok_per_s) if timing.decode_tok_per_s else None,
            perplexity_wikitext2=ppl,
            kl_divergence_nats=kl,
            hellaswag_acc=hellaswag,
            arc_easy_acc=arc,
            gsm8k_acc=gsm8k,
            hardware={"cuda": hw.cuda, "device": hw.device_name, "cpu": hw.cpu_count, "ram_gb": hw.ram_gb},
            notes=json.dumps({"prompt_lengths": list(prompt_lengths), "new_tokens": args.new_tokens}),
        )
        store.append(record)
        print(f"  load={timing.load_seconds or load_s:.2f}s "
              f"peak_mem={peak_mem / (1024 ** 3):.2f}GB "
              f"size={size_bytes / (1024 ** 3) if size_bytes else 0:.2f}GB "
              f"TTFT={record.ttft_seconds:.4f}s "
              f"tok/s={record.decode_tok_per_s:.1f} "
              f"PPL={ppl if ppl is not None else 'n/a'}")

        # Keep FP16 loaded as the KL reference (it is first in the registry).
        if name == "fp16" and model_ref is not None and args.kl:
            base_model = model_ref

    # ---- KV-cache sweep (llama.cpp) ----
    if not args.skip_kv:
        bin_path = _llama_cpp_bin("llama-cli") or _llama_cpp_bin("llama-main")
        if bin_path:
            gguf_v = variant("gguf-q4_k_m")
            repo = args.gguf_repo or os.getenv("QUANTBENCH_GGUF_REPO")
            if repo and tok_for_prompts:
                gguf_path = download_gguf(repo, gguf_v.gguf_filename)
                kv_prompts = make_prompts_from_tokenizer(
                    tok_for_prompts, (512, 1024, 2048, 4096, 8192)
                )
                print("\n=== KV-cache sweep (llama.cpp) ===")
                kv_results = sweep_llama_cpp_cache(
                    bin_path, gguf_path, kv_prompts,
                    n_predict=args.new_tokens,
                    n_threads=hw.cpu_count or 1,
                )
                kv_out = Path(args.results_dir) / "kv_results.jsonl"
                with kv_out.open("a", encoding="utf-8") as f:
                    for r in kv_results:
                        f.write(json.dumps({
                            "variant": r.variant,
                            "cache_kind": r.cache_kind,
                            "context_length": r.context_length,
                            "batch_size": r.batch_size,
                            "prefill_seconds": [round(x, 6) for x in r.prefill_seconds],
                            "decode_tok_per_s": [
                                round(x, 4) if isinstance(x, float) and not math.isnan(x) else None
                                for x in r.decode_tok_per_s
                            ],
                        }) + "\n")
                print(f"KV sweep written to {kv_out}")
            else:
                print("KV sweep skipped: need --gguf-repo and a working tokenizer.")
        else:
            print("KV sweep skipped: no llama.cpp binary found (set LLAMA_CPP_BIN).")

    # ---- plots ----
    plot_dir = plot_all(args.results_dir, args.plots_dir)
    print(f"\nPlots: {plot_dir}")
    print(f"Results: {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
