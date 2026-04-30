# CS336 LLM Inference Lab

A from-scratch mini LLM inference lab following the Stanford CS336 learning path.

This project starts from a correct PyTorch TinyGPT baseline and gradually moves toward modern LLM inference techniques, including BPE tokenization, autoregressive generation, KV cache, attention profiling, CUDA/Triton kernels, FlashAttention-style attention, quantization, and a toy vLLM-style inference scheduler.

---

## Project Vision

The goal of this project is not only to study LLM concepts, but also to implement the full path from model basics to inference systems.

The project will gradually cover:

- TinyGPT / Transformer baseline
- BPE tokenizer
- training and generation scripts
- greedy / temperature / top-k / top-p sampling
- KV cache for autoregressive decoding
- attention and operator profiling
- CUDA / Triton kernels for reduction, softmax, RMSNorm, and attention
- FlashAttention-style attention
- W8A8 quantization and GPTQ experiments
- toy LLM inference engine with prefill/decode separation and simple scheduling

---

## Current Status

The current version implements a minimal TinyGPT forward baseline.

- [x] `GPTConfig`
- [x] `CausalSelfAttention`
- [x] `TransformerBlock`
- [x] `TinyGPT` forward pass
- [x] Cross entropy loss
- [x] Shape tests for attention / block / TinyGPT
- [x] Basic project structure with `src/`, `examples/`, and `tests/`

Current verified forward behavior:

```text
input_ids: (B, T)
logits:    (B, T, vocab_size)
loss:      scalar or None
```

---

## Project Structure

```text
cs336-llm-inference-lab/
├── README.MD
├── requirements.txt
├── docs/
├── examples/
│   ├── test_attention.py
│   ├── test_block.py
│   └── train_tiny_gpt.py
├── src/
│   └── mini_llm/
│       ├── __init__.py
│       ├── tokenizer/
│       │   ├── __init__.py
│       │   └── bpe.py
│       └── model/
│           ├── __init__.py
│           ├── config.py
│           ├── attention.py
│           ├── transformer.py
│           └── tiny_GPT.py
└── tests/
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/lv76/cs336-llm-inference-lab.git
cd cs336-llm-inference-lab
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For local development, run scripts with:

```bash
PYTHONPATH=src python examples/train_tiny_gpt.py
```

---

## Run Examples

Test causal self-attention:

```bash
PYTHONPATH=src python examples/test_attention.py
```

Test TransformerBlock:

```bash
PYTHONPATH=src python examples/test_block.py
```

Test TinyGPT forward and loss:

```bash
PYTHONPATH=src python examples/train_tiny_gpt.py
```

Expected output includes:

```text
logits shape: (B, T, vocab_size)
loss: scalar
```

---

## Roadmap

### Milestone 0: TinyGPT Forward Baseline

- [x] Define model config
- [x] Implement causal self-attention
- [x] Implement TransformerBlock
- [x] Implement TinyGPT forward pass
- [x] Compute cross entropy loss
- [x] Add basic shape tests

### Milestone 1: Tokenizer and Toy Training

- [ ] Character-level tokenizer baseline
- [ ] BPE tokenizer from scratch
- [ ] Tokenizer encode/decode tests
- [ ] Small text dataset loader
- [ ] Training loop
- [ ] AdamW optimizer
- [ ] Learning rate scheduler
- [ ] Gradient clipping
- [ ] Checkpoint save/load
- [ ] Validation loss tracking

### Milestone 2: Decoding and Generation

- [ ] Implement `generate()`
- [ ] Greedy decoding
- [ ] Temperature sampling
- [ ] Top-k sampling
- [ ] Top-p sampling
- [ ] Repetition penalty
- [ ] Batched generation
- [ ] Streaming-style token generation

### Milestone 3: KV Cache

- [ ] Separate training forward and inference forward
- [ ] Implement KV cache for autoregressive decoding
- [ ] Compare generation with and without KV cache
- [ ] Separate prefill and decode stages
- [ ] Support batched KV cache
- [ ] Study paged attention ideas
- [ ] Prototype prefix cache

### Milestone 4: Model Architecture Improvements

- [ ] RMSNorm
- [ ] SwiGLU MLP
- [ ] RoPE positional embedding
- [ ] Weight tying between token embedding and LM head
- [ ] Configurable model variants: tiny / small / medium

### Milestone 5: Profiling

- [ ] Profile attention
- [ ] Profile softmax
- [ ] Profile RMSNorm / LayerNorm
- [ ] Profile matmul / linear layers
- [ ] Measure latency, throughput, and memory usage
- [ ] Compare PyTorch eager mode with optimized implementations
- [ ] Add benchmark scripts for tokens/sec and ms/token

### Milestone 6: CUDA / Triton Kernel Lab

The kernel optimization path will follow:

```text
reduction → softmax → online softmax → RMSNorm → attention → FlashAttention-style attention
```

Planned kernels:

- [ ] CUDA sum reduction
- [ ] CUDA max reduction
- [ ] CUDA softmax
- [ ] CUDA online softmax
- [ ] CUDA RMSNorm
- [ ] Triton softmax
- [ ] Triton RMSNorm
- [ ] Triton attention prototype
- [ ] FlashAttention-style attention prototype

Note: GEMM is already highly optimized by PyTorch, cuBLAS, and Tensor Cores. The early optimization focus will be on reduction, softmax, normalization, and attention-related kernels rather than trying to beat cuBLAS matmul.

### Milestone 7: Quantization

- [ ] FP32 baseline
- [ ] FP16 / BF16 inference
- [ ] Dynamic quantization experiments
- [ ] W8A8 quantization prototype
- [ ] Per-tensor vs per-channel quantization
- [ ] Calibration dataset
- [ ] GPTQ-style post-training quantization
- [ ] Compare accuracy and speed before/after quantization

### Milestone 8: Toy LLM Inference Engine

- [ ] Define request / sequence abstraction
- [ ] Separate prefill and decode
- [ ] Batch inference
- [ ] Continuous batching prototype
- [ ] Simple scheduler
- [ ] KV cache memory manager
- [ ] Toy paged KV cache
- [ ] Request lifecycle tracing
- [ ] vLLM-style scheduler study notes

### Milestone 9: Engineering

- [ ] Unit tests for tokenizer
- [ ] Unit tests for attention mask
- [ ] Unit tests for generation
- [ ] Unit tests for KV cache correctness
- [ ] Benchmark scripts
- [ ] GitHub Actions CI
- [ ] Documentation for each milestone
- [ ] Clean examples for every major feature

---

## Learning Notes

This project follows a "correctness first, optimization second, systemization last" principle.

The development order is:

```text
1. Build a correct PyTorch baseline
2. Add tokenizer, training, and generation
3. Separate training and inference paths
4. Add KV cache and benchmark decoding
5. Profile attention and key operators
6. Replace selected PyTorch operators with custom CUDA/Triton kernels
7. Build a toy inference engine with scheduling and memory management
```

---

## Long-Term Goal

The long-term goal is to build a small but complete LLM inference learning system:

```text
TinyGPT
→ tokenizer
→ training
→ generation
→ KV cache
→ profiling
→ CUDA/Triton kernels
→ FlashAttention-style attention
→ quantization
→ toy inference scheduler
```

This project is designed as a hands-on bridge between LLM theory, PyTorch implementation, GPU kernel optimization, and inference system design.
