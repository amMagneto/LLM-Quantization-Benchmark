"""Quality measurements: WikiText-2 perplexity, lm-eval-harness, KL divergence."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import tempfile
from typing import Optional, Sequence

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def wiki_text2_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_length: int = 2048,
    stride: int = 512,
    device: Optional[str | torch.device] = None,
) -> float:
    """Sliding-window WikiText-2 perplexity (standard transformers-style eval).

    Cheap and sensitive to quantization damage.
    """
    device = device or model.device
    from datasets import load_dataset  # type: ignore  (optional dependency)

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in dataset["text"] if t.strip())
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)

    nlls = []
    final_end = 0
    for i in range(0, input_ids.size(1), stride):
        begin_loc = max(i + stride - max_length, 0)
        end_loc = min(i + stride, input_ids.size(1))
        trg_len = end_loc - i  # target tokens in this window
        input_window = input_ids[:, begin_loc:end_loc]
        target_window = input_window.clone()
        target_window[:, :-trg_len] = -100  # only the last trg_len tokens are targets
        with torch.no_grad():
            out = model(input_window, labels=target_window)
        nlls.append(out.loss * trg_len)
        final_end = end_loc

    if not nlls:
        return float("nan")
    return float(torch.exp(torch.stack(nlls).sum() / max(final_end, 1)))


def _lm_eval_parse(output_path: str) -> dict:
    with open(output_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_lm_eval(
    model: str,
    model_args: str,
    *,
    tasks: Sequence[str] = ("hellaswag", "arc_easy", "gsm8k"),
    num_fewshot: int = 0,
    limit: Optional[int] = None,
    batch_size: str | int = "auto",
    device: str = "cpu",
    apply_chat_template: bool = False,
) -> dict:
    """Run lm-evaluation-harness as a subprocess and return parsed results.

    Requires lm-eval-harness installed and on PATH (``lm-eval``).
    """
    cmd = [
        "lm-eval",
        "--model",
        model,
        "--model_args",
        model_args,
        "--tasks",
        ",".join(tasks),
        "--num_fewshot",
        str(num_fewshot),
        "--batch_size",
        str(batch_size),
        "--device",
        device,
    ]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if apply_chat_template:
        cmd += ["--apply_chat_template"]
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "results.json")
        cmd += ["--output_path", out_path]
        subprocess.run(cmd, check=True)
        return _lm_eval_parse(out_path)


def extract_lm_eval_acc(results: dict, task: str) -> Optional[float]:
    """Pull the accuracy metric from an lm-eval results dict."""
    results = results.get("results", results)
    task_results = results.get(task, {})
    for key, value in task_results.items():
        if key.startswith(("acc", "acc_norm")) and isinstance(value, (int, float)):
            return float(value)
    return None


def kl_divergence_vs_fp16(
    base_model: PreTrainedModel,
    variant_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    *,
    batch_size: int = 4,
    max_length: int = 512,
    device: Optional[str | torch.device] = None,
) -> float:
    """Mean KL(variant || base) over a fixed text set, in nats.

    A more sensitive quality signal than perplexity alone; requires the same
    tokenizer for both models.
    """
    import torch.nn.functional as F

    device = device or base_model.device
    base_model.eval()
    variant_model.eval()

    total_kl = 0.0
    total_tokens = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            base_logits = base_model(**enc).logits
            var_logits = variant_model(**enc).logits

        base_log_probs = F.log_softmax(base_logits, dim=-1)
        var_log_probs = F.log_softmax(var_logits, dim=-1)
        base_probs = base_log_probs.exp()
        kl = (base_probs * (base_log_probs - var_log_probs)).sum(dim=-1)

        mask = enc["attention_mask"].bool()
        total_kl += float((kl * mask).sum())
        total_tokens += int(mask.sum())

    base_model.train()
    variant_model.train()
    return total_kl / max(total_tokens, 1)
