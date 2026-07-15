# Design — rope-vs-absolute-pe-benchmark

For findings and usage, see [README.md](README.md).

---

## Objective

Compare absolute positional embeddings (GPT-2 style) vs rotary position embeddings (RoPE, LLaMA/Qwen style) across attention behavior, eviction tolerance, perplexity, and throughput.

---

## Models

### GPT-2-medium (354M)
- Absolute learned positional embeddings
- max_positions = 1024
- 24 layers, 16 heads

### Qwen2-0.5B (494M)
- Rotary Position Embeddings (RoPE)
- max_positions = 32768
- 24 layers, 14 heads

---

## Four Experiments

### 1. Attention sink measurement
Extract attention weights from all layers.
Compute attention mass received by first 1/4/8 tokens from tail queries.
Compare boost over uniform baseline.

### 2. Perplexity at different context lengths
Full forward pass at seq_len = 128, 256, 512, 768.
Cross-entropy loss over shifted logits.

### 3. KV-cache eviction tolerance
Prefix of 512 tokens. Test three policies:
- Full context (baseline)
- Sliding window (recent tokens only)
- Sink8 + window (first 8 + recent)

At budgets 64, 128, 256. Report PPL ratio vs baseline.

### 4. Decode throughput
Prefill + 32 decode steps with KV-cache.
Report tokens/second.

---

## Why These Experiments Connect

The attention sink profiler showed that GPT-2 concentrates attention on early tokens.
The KV-cache eviction benchmark showed that evicting those tokens is catastrophic.

This project tests whether RoPE models behave differently — and the answer is: **yes, but only moderately**.

Both PE types show strong sinks.
Both PE types degrade under aggressive eviction.
The quantitative difference is ~25-37%, not a qualitative regime change.

---

## File Structure

~~~text
rope-vs-absolute-pe-benchmark/
├── rope_benchmark.py
├── plot_rope.py
├── README.md
├── DESIGN.md
├── LICENSE
├── requirements.txt
├── results/
└── plots/
~~~
