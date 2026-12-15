"""QuantBench: an LLM quantization benchmarking harness.

Compares FP16/BF16, bitsandbytes (INT8 / NF4), GPTQ, AWQ and GGUF (llama.cpp)
variants on size, memory, load time, TTFT, decode throughput and quality.
"""

__version__ = "0.1.0"
