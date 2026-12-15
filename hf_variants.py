"""Hugging Face variant loaders: FP16/BF16, bitsandbytes (INT8 / NF4), GPTQ, AWQ."""

from __future__ import annotations

from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def load_hf(
    model_id: str,
    *,
    quant: Optional[str] = None,
    bits: Optional[int] = None,
    torch_dtype: str = "auto",
    load_in_8bit: bool = False,
    load_in_4bit: bool = False,
    bnb_4bit_compute_dtype: str = "float16",
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_use_double_quant: bool = False,
    trust_remote_code: bool = True,
    device_map: str | None = "auto",
    **kwargs,
):
    """Load a causal LM with the requested quantization configuration.

    Supported ``quant`` values: None, "gptq", "awq". For GPTQ/AWQ the model
    repository must already contain a quantized checkpoint (see config notes),
    or use quantize_and_save() to build one locally first.
    """
    load_kwargs: dict = dict(trust_remote_code=trust_remote_code)
    if device_map:
        load_kwargs["device_map"] = device_map
    if torch_dtype != "auto":
        load_kwargs["torch_dtype"] = _dtype(torch_dtype)

    if load_in_8bit:
        load_kwargs["load_in_8bit"] = True
    if load_in_4bit:
        load_kwargs["load_in_4bit"] = True
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=_dtype(bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        )
    load_kwargs.update(kwargs)

    if quant == "gptq":
        try:
            from auto_gptq import AutoGPTQForCausalLM  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "auto-gptq is required for GPTQ variants: pip install auto-gptq"
            ) from exc
        model = AutoGPTQForCausalLM.from_pretrained(model_id, **load_kwargs)
    elif quant == "awq":
        try:
            from awq import AutoAWQForCausalLM  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "autoawq is required for AWQ variants: pip install autoawq"
            ) from exc
        model = AutoAWQForCausalLM.from_pretrained(model_id, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def hf_local_size(model_id: str) -> int | None:
    """Bytes on disk for a cached HF model (config download populates the cache)."""
    try:
        from huggingface_hub import hf_hub_download
        from pathlib import Path

        p = Path(hf_hub_download(model_id, "config.json"))
        return sum(f.stat().st_size for f in p.parent.rglob("*") if f.is_file())
    except Exception:
        return None


def quantize_and_save_gptq(
    model_id: str,
    output_dir: str,
    *,
    bits: int = 4,
    group_size: int = 128,
    dataset: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    nsamples: int = 128,
    seqlen: int = 2048,
) -> str:
    """Quantize a base model with auto-gptq (weight-only) and save it locally.

    This is the "quantize yourself" path from the blueprint. Returns the
    output directory, which can then be used as a variant's model_id.
    """
    from auto_gptq import AutoGPTQForCausalLM  # type: ignore
    from auto_gptq.modeling import BaseQuantizeConfig  # type: ignore
    from datasets import load_dataset  # type: ignore

    quantize_config = BaseQuantizeConfig(
        bits=bits,
        group_size=group_size,
        sym=True,
        desc_act=False,
    )
    model = AutoGPTQForCausalLM.from_pretrained(model_id, quantize_config=quantize_config)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    data = load_dataset(dataset, dataset_config, split="train")
    examples = [tokenizer(x["text"], return_tensors="pt") for x in data.select(range(nsamples))]
    model.quantize(examples)
    model.save_quantized(output_dir, safetensors=True)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def quantize_and_save_awq(
    model_id: str,
    output_dir: str,
    *,
    bits: int = 4,
    group_size: int = 128,
    dataset: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    nsamples: int = 128,
    seqlen: int = 2048,
) -> str:
    """Quantize a base model with autoawq and save it locally.

    Warning: autoawq's quantization API changes between versions; inspect the
    installed autoawq docs if this fails.
    """
    try:
        from awq import AutoAWQForCausalLM  # type: ignore
    except ImportError as exc:
        raise ImportError("autoawq is required for AWQ quantization: pip install autoawq") from exc

    quant_config = {"zero_point": True, "q_group_size": group_size, "w_bit": bits, "version": "GEMM"}
    model = AutoAWQForCausalLM.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    from datasets import load_dataset  # type: ignore

    data = load_dataset(dataset, dataset_config, split="train")
    model.quantize(tokenizer, quant_config=quant_config, cali_dataset=data.select(range(nsamples)))
    model.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
