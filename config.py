"""QuantBench configuration: default model, hardware profile, variant registry."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

try:
    import psutil  # type: ignore

    _HAS_PSUTIL = True
except Exception:  # pragma: no cover - psutil is optional
    _HAS_PSUTIL = False


DEFAULT_MODEL_ID = os.getenv("QUANTBENCH_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
DEFAULT_PROMPT_LENGTHS = (128, 512, 2048)
DEFAULT_NEW_TOKENS = 256
DEFAULT_WARMUP = 3
DEFAULT_REPEATS = 10

# Default GGUF source: bartowski's GGUF uploads. Override with
# QUANTBENCH_GGUF_REPO or per-variant gguf_repo/gguf_filename.
GGUF_DEFAULT_REPO = os.getenv("QUANTBENCH_GGUF_REPO", "bartowski/Qwen2.5-1.5B-Instruct-GGUF")


@dataclass
class Variant:
    """A single model variant to benchmark."""

    name: str                      # short unique id, e.g. "gguf-q4_k_m"
    family: str                    # "hf" | "gguf-bin" | "gguf-python"
    kind: str                      # human readable, e.g. "GGUF-Q4_K_M"
    loader: str                    # dotted path of the loader callable
    loader_kwargs: dict = field(default_factory=dict)
    model_id: Optional[str] = None            # HF repo id (defaults to DEFAULT_MODEL_ID)
    gguf_repo: Optional[str] = None           # HF repo hosting the GGUF file
    gguf_filename: Optional[str] = None       # GGUF file name inside the repo
    bits: Optional[int] = None                # nominal bit width


@dataclass
class HardwareProfile:
    cuda: bool
    device_name: Optional[str]
    cpu_count: int
    ram_gb: float


def detect_hardware() -> HardwareProfile:
    import torch

    cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda else None
    ram_gb = 0.0
    if _HAS_PSUTIL:
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    return HardwareProfile(
        cuda=cuda,
        device_name=device_name,
        cpu_count=os.cpu_count() or 1,
        ram_gb=round(ram_gb, 2),
    )


# ---------------------------------------------------------------------------
# Variant registry
# ---------------------------------------------------------------------------

def _kw(quant: Optional[str] = None, **extra) -> dict:
    kw: dict = {}
    if quant:
        kw["quant"] = quant
    kw.update(extra)
    return kw


VARIANTS: dict[str, Variant] = {
    # ---- Hugging Face (CUDA recommended; fp16/bf16 also run slowly on CPU) ----
    "fp16": Variant(
        name="fp16",
        family="hf",
        kind="FP16",
        loader="quantbench.hf_variants.load_hf",
        loader_kwargs=_kw(torch_dtype="float16"),
    ),
    "bf16": Variant(
        name="bf16",
        family="hf",
        kind="BF16",
        loader="quantbench.hf_variants.load_hf",
        loader_kwargs=_kw(torch_dtype="bfloat16"),
    ),
    "bnb-int8": Variant(
        name="bnb-int8",
        family="hf",
        kind="bitsandbytes-INT8",
        loader="quantbench.hf_variants.load_hf",
        loader_kwargs=_kw(load_in_8bit=True),
        bits=8,
    ),
    "bnb-nf4": Variant(
        name="bnb-nf4",
        family="hf",
        kind="bitsandbytes-NF4",
        loader="quantbench.hf_variants.load_hf",
        loader_kwargs=_kw(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ),
        bits=4,
    ),
    "gptq-4bit": Variant(
        name="gptq-4bit",
        family="hf",
        kind="GPTQ-4bit",
        loader="quantbench.hf_variants.load_hf",
        loader_kwargs=_kw(quant="gptq", bits=4),
        bits=4,
        # NOTE: model_id must point at a pre-quantized GPTQ repo (or run
        # quantize_and_save() first), e.g. "TheBloke/...-GPTQ".
    ),
    "awq-4bit": Variant(
        name="awq-4bit",
        family="hf",
        kind="AWQ-4bit",
        loader="quantbench.hf_variants.load_hf",
        loader_kwargs=_kw(quant="awq", bits=4),
        bits=4,
    ),
    # ---- GGUF via llama.cpp (CPU-friendly) ----
    "gguf-q8_0": Variant(
        name="gguf-q8_0",
        family="gguf-bin",
        kind="GGUF-Q8_0",
        loader="quantbench.gguf_variants.load_gguf_bin",
        gguf_filename="Qwen2.5-1.5B-Instruct-Q8_0.gguf",
    ),
    "gguf-q5_k_m": Variant(
        name="gguf-q5_k_m",
        family="gguf-bin",
        kind="GGUF-Q5_K_M",
        loader="quantbench.gguf_variants.load_gguf_bin",
        gguf_filename="Qwen2.5-1.5B-Instruct-Q5_K_M.gguf",
    ),
    "gguf-q4_k_m": Variant(
        name="gguf-q4_k_m",
        family="gguf-bin",
        kind="GGUF-Q4_K_M",
        loader="quantbench.gguf_variants.load_gguf_bin",
        gguf_filename="Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
    ),
    "gguf-q3_k_m": Variant(
        name="gguf-q3_k_m",
        family="gguf-bin",
        kind="GGUF-Q3_K_M",
        loader="quantbench.gguf_variants.load_gguf_bin",
        gguf_filename="Qwen2.5-1.5B-Instruct-Q3_K_M.gguf",
    ),
    "gguf-q2_k": Variant(
        name="gguf-q2_k",
        family="gguf-bin",
        kind="GGUF-Q2_K",
        loader="quantbench.gguf_variants.load_gguf_bin",
        gguf_filename="Qwen2.5-1.5B-Instruct-Q2_K.gguf",
    ),
}

VARIANT_GROUPS: dict[str, list[str]] = {
    "all": sorted(VARIANTS),
    "hf": sorted(n for n, v in VARIANTS.items() if v.family == "hf"),
    "gguf": sorted(n for n, v in VARIANTS.items() if v.family.startswith("gguf")),
    "weight_only": ["fp16", "bf16", "bnb-int8", "bnb-nf4", "gptq-4bit", "awq-4bit"],
}


def variant(name: str) -> Variant:
    if name not in VARIANTS:
        raise KeyError(f"unknown variant {name!r}; available: {sorted(VARIANTS)}")
    return VARIANTS[name]


def model_id_for(v: Variant) -> str:
    return v.model_id or DEFAULT_MODEL_ID
