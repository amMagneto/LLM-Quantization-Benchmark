<p align="center">
  <img src="assets/hero.svg" alt="QuantBench banner — a dense 16-bit model compressing to a ~4-bit model beside a size-vs-quality Pareto chart" width="100%">
</p>

<h1 align="center">QuantBench</h1>

<p align="center">
  <strong>Smaller. Faster. Still smart?</strong><br>
  A benchmark harness that puts every LLM quantization variant on the same scale —
  size, memory, speed, and quality — so the trade-off is a chart, not a guess.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-%3E%3D2.3-orange">
  <img alt="Model Qwen2.5-1.5B-Instruct" src="https://img.shields.io/badge/Model-Qwen2.5--1.5B--Instruct-8B5CF6">
  <img alt="Hardware CPU or CUDA" src="https://img.shields.io/badge/Hardware-CPU%20%C2%B7%20CUDA-14B8A6">
  <img alt="Backends Hugging Face and GGUF via llama.cpp" src="https://img.shields.io/badge/Backends-HF%20%C2%B7%20GGUF%20%C2%B7%20llama.cpp-334155">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#variants">Variants</a> ·
  <a href="#what-it-measures">What it measures</a> ·
  <a href="#measured-preview">Measured preview</a> ·
  <a href="#outputs">Outputs</a> ·
  <a href="#cli-reference">CLI reference</a> ·
  <a href="#architecture">Architecture</a>
</p>

---

> **In one sentence:** QuantBench loads the same model eleven different ways
> (FP16 down to GGUF Q2_K), times each one identically, scores its quality,
> and writes one comparable record per variant — then plots the Pareto frontier.

## Why

Quantization marketing is one-sided: every method is "4× smaller" and "just as
fast". The interesting questions are the trade-offs:

- How much quality do you actually lose at 4 bits? At 3? At 2?
- Does decode really speed up, or only shrink the file?
- Does TTFT improve, or does prefill stay compute-bound?
- Where is the knee of the curve — the smallest variant that is still *good*?

QuantBench answers with measurements, not vibes:

| Question | Where it shows up |
|---|---|
| What costs the least disk / RAM? | `size_on_disk_gb`, `peak_memory_gb` → `pareto_size_quality.png` |
| What feels fastest? | `ttft_seconds` (first token) and `decode_tok_per_s` → `tps_quality.png` |
| What breaks first as bits shrink? | WikiText-2 perplexity, KL vs FP16, lm-eval accuracy |
| Does KV-cache quantization help at long context? | `kv_results.jsonl` → `latency_context.png` |

## What it measures

![QuantBench metrics — size, peak memory, load time, TTFT, decode tok/s, quality](assets/metrics.svg)

| Metric | How it is measured |
|---|---|
| Size on disk | HF cache footprint (`hf_local_size()`) or the GGUF file size |
| Peak memory | `torch.cuda.max_memory_allocated()` on CUDA; `getrusage` RSS fallback where available |
| Load time | Cold load timed around the loader, with `torch.cuda.synchronize()` guarding the stopwatch |
| TTFT | Time for a 1-token generation (`max_new_tokens=1`), CUDA-synchronised |
| Decode tok/s | `(generated − 1) / (t_total − TTFT)` over 256 greedy tokens |
| Quality | WikiText-2 perplexity, KL divergence vs FP16, and lm-eval-harness (HellaSwag · ARC-Easy · GSM8K) |

Every variant sees the **same fixed prompts** (128 / 512 / 2048 tokens by
default), **greedy decoding**, warmup runs, and repeated timing with the
**median** reported — so differences are the variant, not the weather.

## Variants

![Variant spectrum — nominal weight bits per variant, schematic](assets/variant-spectrum.svg)

*Bar length ∝ nominal bits in the variant name. Actual file size varies with
scales, metadata and overhead — measured sizes land in `results.csv`.*

| Variant ID | Kind | Backend | Requires | Notes |
|---|---|---|---|---|
| `fp16` | FP16 | Hugging Face | — | Baseline; runs on CPU, slowly |
| `bf16` | BF16 | Hugging Face | — | Baseline; runs on CPU, slowly |
| `bnb-int8` | bitsandbytes INT8 | Hugging Face | CUDA | Auto-skipped without a GPU |
| `bnb-nf4` | bitsandbytes NF4 (+ double quant) | Hugging Face | CUDA | Auto-skipped without a GPU |
| `gptq-4bit` | GPTQ 4-bit | Hugging Face | CUDA | Needs a **pre-quantized** checkpoint (see Caveats) |
| `awq-4bit` | AWQ 4-bit | Hugging Face | CUDA | Needs a **pre-quantized** checkpoint (see Caveats) |
| `gguf-q8_0` | GGUF Q8_0 | llama.cpp | — | The CPU-friendly path |
| `gguf-q5_k_m` | GGUF Q5_K_M | llama.cpp | — | The CPU-friendly path |
| `gguf-q4_k_m` | GGUF Q4_K_M | llama.cpp | — | The CPU-friendly path; also the KV-sweep model |
| `gguf-q3_k_m` | GGUF Q3_K_M | llama.cpp | — | The CPU-friendly path |
| `gguf-q2_k` | GGUF Q2_K | llama.cpp | — | The CPU-friendly path; expect the quality cliff |

Select by name or by group: `all` (default), `hf`, `gguf`, `weight_only`
(the six HF variants).

Default model: **`Qwen/Qwen2.5-1.5B-Instruct`**.
Default GGUF source: **`bartowski/Qwen2.5-1.5B-Instruct-GGUF`**.

## Quick start

**Prerequisites**

| Need | Why |
|---|---|
| Python 3.10+ | Runner and dependencies |
| A llama.cpp binary (`llama-cli` / `llama-main`) | GGUF timings — or install `llama-cpp-python` as the fallback |
| CUDA GPU (optional) | Required for bitsandbytes / GPTQ / AWQ variants and lm-eval |

> [!IMPORTANT]
> Run everything from the **parent directory of the `quantbench/` folder**
> (the folder containing `quantbench/`), not from inside it. The package uses
> relative imports and is invoked as `python -m quantbench.run` — running it
> from inside `quantbench/` fails with `ModuleNotFoundError: quantbench`.
> Output paths (`results/`, `plots/`) are relative to where you run it.

<details>
<summary><strong>Install — Windows (PowerShell)</strong></summary>

```powershell
# from the parent directory of quantbench/
python -m venv .venv
.\.venv\Scripts\activate
pip install -r quantbench/requirements.txt
```

</details>

<details>
<summary><strong>Install — Linux / macOS</strong></summary>

```bash
# from the parent directory of quantbench/
python -m venv .venv
source .venv/bin/activate
pip install -r quantbench/requirements.txt
```

</details>

```bash
# 0 · Sanity check the CLI
python -m quantbench.run --help

# 1 · Smoke test — a quick subset with reduced quality limits
python -m quantbench.run --variants fp16,bnb-nf4,gguf-q4_k_m --quick

# 2 · CPU-only GGUF run (needs llama.cpp on PATH / LLAMA_CPP_BIN, or llama-cpp-python)
python -m quantbench.run --variants gguf \
  --gguf-repo bartowski/Qwen2.5-1.5B-Instruct-GGUF

# 3 · Full CUDA run — every variant, lm-eval accuracy, KL vs FP16
python -m quantbench.run --variants all --lm-eval --kl
```

![Illustrative QuantBench terminal output](assets/terminal.svg)

*Terminal sketch — values depend on your hardware; run the commands above to get yours.*

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `QUANTBENCH_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | HF model for base / HF variants |
| `QUANTBENCH_GGUF_REPO` | `bartowski/Qwen2.5-1.5B-Instruct-GGUF` | HF repo hosting the GGUF files |
| `LLAMA_CPP_BIN` | *(unset)* | Directory containing `llama-cli` / `llama-main` |

## How a run flows

![QuantBench workflow — configure, registry, load and time, generate, quality, record and plot](assets/workflow.svg)

1. **Configure** — CLI flags + env vars; `detect_hardware()` probes CUDA, CPU count and RAM.
2. **Registry** — the 11 variants in `config.py` are resolved from `--variants`.
3. **Load + time** — cold load timed around the loader; peak memory tracked.
   HF variants load in-process via Transformers; GGUF files download from the
   Hub and run via the `llama-cli` binary if found, else `llama-cpp-python`.
4. **Generate** — fixed-length prompts (128/512/2048), greedy decoding,
   warmup + repeats; TTFT and decode tok/s recorded.
5. **Quality** — HF path only: WikiText-2 perplexity always (unless
   `--skip-quality`), KL vs the kept FP16 reference with `--kl`, lm-eval
   accuracy with `--lm-eval` (CUDA only).
6. **Record + plot** — one `BenchRecord` appended per variant, a KV-cache
   sweep over llama.cpp, then the three plots.

Design rules that keep comparisons honest:

- **Same inputs for every variant** — fixed prompts, greedy decoding, median of repeats.
- **CUDA-synchronised timers** around every measurement.
- **Skips are explicit, not silent** — CUDA-only variants are skipped
  automatically on CPU machines, with a printed reason.

## Measured preview

Schematics show *how* to read the results; this plot shows *real measured
numbers* — from a sibling CPU-only study of the same model (llama.cpp b13171,
AMD Ryzen 5 6600H, Windows), included so you know what shape to expect.
QuantBench itself measures whatever hardware **you** run it on.

![Measured quality vs size from the sibling QuantLab study: Q4_K_M is the knee at 0.92 GB; Q2_K falls off a cliff](assets/pareto-measured.svg)

What that sibling run found (its hardware, its engine — treat as a preview,
not as QuantBench output):

- **Q4_K_M is the knee:** 0.92 GB, KL 0.050 vs F16, and 2.76× F16's decode
  speed at 2048-token context. Decode sped up monotonically as bits fell
  (Q8_0 1.72× → Q2_K 3.12×), but…
- **…Q2_K is a cliff:** WikiText-2 perplexity +157% vs F16 for only +13%
  decode speed over Q4_K_M. The last few hundred MB cost almost all the quality.
- **KV-cache quantization is picky:** quantized-K helped with `q8_0` V cache
  under flash attention (perplexity stayed sane), while `q4_0` V collapsed
  (perplexity 1751 vs 9.1 for F16 KV) — a reminder to measure, not assume.

## Outputs

```text
results/
├── results.jsonl      # one BenchRecord per variant (append-only source of truth)
├── results.csv        # rewritten from the JSONL after every variant
└── kv_results.jsonl   # llama.cpp KV-cache sweep rows
plots/
├── pareto_size_quality.png   # quality vs size, Pareto frontier
├── tps_quality.png           # decode tok/s vs quality
└── latency_context.png       # prefill / decode vs context length (KV sweep)
```

Each record carries the full per-variant picture (shape shown; values are
whatever your hardware measured):

```jsonc
{
  "variant": "gguf-q4_k_m",          // registry id
  "family": "gguf-bin",              // "hf" | "gguf-bin"
  "kind": "GGUF-Q4_K_M",
  "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
  "bits": null,
  "size_on_disk_gb": 0.0,            // derived: size_on_disk_bytes / 1024³
  "load_seconds": 0.0,
  "peak_memory_gb": 0.0,             // derived: peak_memory_bytes / 1024³
  "ttft_seconds": 0.0,               // median
  "decode_tok_per_s": 0.0,           // median
  "perplexity_wikitext2": null,
  "kl_divergence_nats": null,
  "hellaswag_acc": null, "arc_easy_acc": null, "gsm8k_acc": null,
  "hardware": { "cuda": false, "device": null, "cpu": 0, "ram_gb": 0.0 }
}
```

Plots are generated from whatever records exist at the end of a run — a chart
whose data is missing is skipped rather than faked.

## CLI reference

`python -m quantbench.run --help`

| Flag | Default | Purpose |
|---|---|---|
| `--variants` | `all` | Names or groups: `all`, `hf`, `gguf`, `weight_only` |
| `--model` | `$QUANTBENCH_MODEL` | HF model id for base / HF variants |
| `--gguf-repo` | `$QUANTBENCH_GGUF_REPO` | HF repo hosting GGUF files |
| `--prompt-lengths` | `128,512,2048` | Prompt token lengths to bench |
| `--new-tokens` | `256` | Tokens generated per decode timing |
| `--warmup` | `3` | Warmup generations before timing |
| `--repeats` | `10` | Timed repeats per prompt (median reported) |
| `--results-dir` | `results` | Where JSONL/CSV records are written |
| `--plots-dir` | `plots` | Where PNG plots are written |
| `--skip-quality` | off | Skip perplexity / KL / lm-eval |
| `--skip-kv` | off | Skip the llama.cpp KV-cache sweep |
| `--lm-eval` | off | Run lm-evaluation-harness (HellaSwag, ARC-Easy, GSM8K) |
| `--kl` | off | KL divergence of logits vs FP16 (slow; keeps FP16 in memory — include `fp16` in `--variants`) |
| `--quick` | off | Fewer quality examples / smaller limits (currently caps the lm-eval limit) |
| `--device` | `auto` | `auto` \| `cpu` \| `cuda` |

## Architecture

| Module | Responsibility |
|---|---|
| `config.py` | Defaults, the `VARIANTS` registry, variant groups, `detect_hardware()` |
| `run.py` | Orchestrator: variant loop, prompt building, quality wiring, KV sweep, plots |
| `bench_core.py` | `measure_load()`, `bench_generate()` — CUDA-synced TTFT/decode timing, peak memory |
| `hf_variants.py` | `load_hf()` (FP16/BF16/bnb/GPTQ/AWQ) + `quantize_and_save_gptq()` / `quantize_and_save_awq()` |
| `gguf_variants.py` | `download_gguf()`, `run_llama_bin()` (llama.cpp timings parsed from output), `run_llama_cpp_python()` |
| `quality.py` | WikiText-2 perplexity, KL vs FP16, `run_lm_eval()` subprocess wrapper |
| `kv_cache.py` | KV-cache sweep over context lengths via llama.cpp |
| `results.py` | `BenchRecord` + `ResultsStore` — append JSONL, rewrite CSV |
| `plots.py` | Pareto / tok-per-sec / latency-vs-context PNGs from `results.jsonl` |

## Caveats

- **GPTQ/AWQ need pre-quantized checkpoints.** Point the variant's `model_id`
  at a quantized repo, or build one first with
  `hf_variants.quantize_and_save_gptq()` / `quantize_and_save_awq()`.
- **Quality metrics are HF-path only** in the current runner — GGUF records
  carry timings and size, with quality left unset. lm-eval additionally
  requires CUDA and is skipped on CPU.
- **GGUF TTFT via `llama-cpp-python` is approximate** (derived from total
  time); the `llama-cli` binary path parses llama.cpp's own reported timings.
- **Peak memory on CPU** uses a `getrusage` fallback where the platform
  provides it (Linux/macOS); on Windows CPU-only runs it may report `0` —
  CUDA figures are unaffected.
- **Perplexity and KL are slow on CPU** — use `--skip-quality` there.
- **Library APIs drift** (HF, llama.cpp, lm-eval-harness flags change between
  versions) — if a loader fails, check the installed version's docs.

## Next experiments

Hypotheses worth testing once a full run lands (not claims): whether decode is
purely bandwidth-bound, whether TTFT surprisingly *rises* under quantization,
whether NF4 loses to Marlin-tuned GPTQ/AWQ kernels, where the ~3-bit quality
cliff sits (especially GSM8K reasoning), and whether KV-cache quantization
only pays off at long context. The measured preview above already pins down
two of them on one laptop: the ~4-bit knee and the 2-bit cliff are real.

---

<p align="center">
  <sub>
    QuantBench · Benchmarks <b>Qwen2.5-1.5B-Instruct</b> across 11 quantization variants<br>
    Diagrams in <code>assets/</code> are schematic — measured numbers come from your own runs in <code>results/</code>,
    except the labelled sibling-study preview in <a href="#measured-preview">Measured preview</a>.
  </sub>
</p>
