"""
RoPE vs Absolute PE benchmark.

Compares:
- GPT-2-medium (absolute learned PE, 354M)
- Qwen2-0.5B (RoPE, 494M)

Measures:
1. Attention sink strength
2. KV-cache eviction tolerance
3. Perplexity at different context lengths
4. Decode throughput
"""

import gc
import json
import math
import os
import time
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda"
DTYPE = torch.float16
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

MODELS = [
    {
        "name": "gpt2-medium",
        "pe_type": "absolute",
        "max_pos": 1024,
    },
    {
        "name": "Qwen/Qwen2-0.5B",
        "pe_type": "rope",
        "max_pos": 32768,
    },
]

NATURAL_TEXT = (
    "In a long technical discussion about artificial intelligence, researchers "
    "analyze how language models process information, how attention mechanisms "
    "work, and how memory systems affect inference performance. They compare "
    "latency, throughput, cache policies, and routing effects across "
    "different workloads while carefully measuring the contribution of each token "
    "position to the final output distribution. "
)


def sync():
    torch.cuda.synchronize()


def load_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=DTYPE, trust_remote_code=True,
            attn_implementation="eager",
        )
    except TypeError:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=DTYPE, trust_remote_code=True,
                attn_implementation="eager",
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=DTYPE, trust_remote_code=True,
            )

    model.config.output_attentions = True
    model.eval().to(DEVICE)
    return tokenizer, model


def build_ids(tokenizer, seq_len):
    chunk = tokenizer(
        NATURAL_TEXT, return_tensors="pt", add_special_tokens=False,
    ).input_ids[0]
    parts = []
    total = 0
    while total < seq_len:
        parts.append(chunk)
        total += chunk.numel()
    return torch.cat(parts)[:seq_len].unsqueeze(0).to(DEVICE)


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 1: Attention sink measurement
# ═══════════════════════════════════════════════════════════════════════════

def measure_attention_sink(model, tokenizer, model_name, pe_type, seq_lens):
    print(f"\n--- Attention sink: {model_name} ({pe_type}) ---")
    rows = []

    for seq_len in seq_lens:
        try:
            input_ids = build_ids(tokenizer, seq_len)
            with torch.inference_mode():
                out = model(
                    input_ids=input_ids,
                    output_attentions=True,
                    use_cache=False,
                    return_dict=True,
                )

            attentions = out.attentions
            if attentions is None or len(attentions) == 0:
                print(f"  seq={seq_len}: no attentions returned")
                continue

            n_layers = len(attentions)
            tail = min(64, seq_len)
            q_start = seq_len - tail

            for layer_idx, layer_attn in enumerate(attentions):
                attn = layer_attn[0].float().cpu()
                tail_attn = attn[:, q_start:, :seq_len]
                mean_received = tail_attn.mean(dim=(0, 1))

                sink_1 = float(mean_received[:1].sum().item())
                sink_4 = float(mean_received[:min(4, seq_len)].sum().item())
                sink_8 = float(mean_received[:min(8, seq_len)].sum().item())

                uniform_share = min(4, seq_len) / seq_len
                boost = sink_4 / uniform_share if uniform_share > 0 else 0

                rows.append({
                    "model": model_name,
                    "pe_type": pe_type,
                    "seq_len": seq_len,
                    "layer": layer_idx,
                    "sink_share_first_1": sink_1,
                    "sink_share_first_4": sink_4,
                    "sink_share_first_8": sink_8,
                    "boost_first_4": boost,
                })

            mean_sink_4 = np.mean([r["sink_share_first_4"] for r in rows if r["seq_len"] == seq_len])
            mean_boost = np.mean([r["boost_first_4"] for r in rows if r["seq_len"] == seq_len])
            print(f"  seq={seq_len}: mean_sink_4={mean_sink_4:.4f}  boost_4={mean_boost:.2f}x")

            del out, attentions
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  seq={seq_len}: FAIL ({str(e)[:60]})")

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 2: Perplexity at different context lengths
# ═══════════════════════════════════════════════════════════════════════════

def measure_perplexity(model, tokenizer, model_name, pe_type, seq_lens):
    print(f"\n--- Perplexity: {model_name} ({pe_type}) ---")
    rows = []

    for seq_len in seq_lens:
        try:
            input_ids = build_ids(tokenizer, seq_len)

            with torch.inference_mode():
                out = model(
                    input_ids=input_ids,
                    use_cache=False,
                    return_dict=True,
                    output_attentions=False,
                )

            logits = out.logits.float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            ppl = math.exp(loss.item())

            rows.append({
                "model": model_name,
                "pe_type": pe_type,
                "seq_len": seq_len,
                "perplexity": ppl,
                "loss": loss.item(),
            })

            print(f"  seq={seq_len}: ppl={ppl:.4f}")

            del out
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  seq={seq_len}: FAIL ({str(e)[:60]})")

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 3: KV-cache eviction tolerance
# ═══════════════════════════════════════════════════════════════════════════

def measure_eviction_tolerance(model, tokenizer, model_name, pe_type, seq_len=512, eval_len=64):
    print(f"\n--- Eviction tolerance: {model_name} ({pe_type}) ---")
    rows = []

    full_ids = build_ids(tokenizer, seq_len + eval_len)
    prefix_ids = full_ids[:, :seq_len]
    continuation = full_ids[:, seq_len:seq_len + eval_len]

    # Baseline: full context
    with torch.inference_mode():
        out = model(input_ids=prefix_ids, use_cache=False, return_dict=True, output_attentions=False)
    logits = out.logits.float()
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = prefix_ids[:, 1:].contiguous()
    baseline_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    ).item()
    baseline_ppl = math.exp(baseline_loss)
    print(f"  baseline (full {seq_len}): ppl={baseline_ppl:.4f}")

    rows.append({
        "model": model_name, "pe_type": pe_type,
        "policy": "full", "budget": seq_len,
        "ppl": baseline_ppl, "ppl_ratio": 1.0,
    })

    # Eviction policies
    budgets = [64, 128, 256]

    for budget in budgets:
        if budget >= seq_len:
            continue

        # Sliding window (recent only)
        sliding_ids = prefix_ids[:, -budget:]
        with torch.inference_mode():
            out = model(input_ids=sliding_ids, use_cache=False, return_dict=True, output_attentions=False)
        logits = out.logits.float()
        loss = F.cross_entropy(
            logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
            sliding_ids[:, 1:].contiguous().view(-1),
        ).item()
        sliding_ppl = math.exp(loss)

        rows.append({
            "model": model_name, "pe_type": pe_type,
            "policy": f"sliding_{budget}", "budget": budget,
            "ppl": sliding_ppl, "ppl_ratio": sliding_ppl / baseline_ppl,
        })

        # Sink + window (keep first 8 + last budget-8)
        sink = 8
        window = budget - sink
        sink_ids = torch.cat([prefix_ids[:, :sink], prefix_ids[:, -window:]], dim=1)
        with torch.inference_mode():
            out = model(input_ids=sink_ids, use_cache=False, return_dict=True, output_attentions=False)
        logits = out.logits.float()
        loss = F.cross_entropy(
            logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
            sink_ids[:, 1:].contiguous().view(-1),
        ).item()
        sink_ppl = math.exp(loss)

        rows.append({
            "model": model_name, "pe_type": pe_type,
            "policy": f"sink8_window{window}", "budget": budget,
            "ppl": sink_ppl, "ppl_ratio": sink_ppl / baseline_ppl,
        })

        print(
            f"  budget={budget}: sliding={sliding_ppl:.2f} ({sliding_ppl/baseline_ppl:.1f}x)  "
            f"sink8+window={sink_ppl:.2f} ({sink_ppl/baseline_ppl:.1f}x)"
        )

    del out
    gc.collect()
    torch.cuda.empty_cache()

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# Experiment 4: Decode throughput
# ═══════════════════════════════════════════════════════════════════════════

def measure_decode_throughput(model, tokenizer, model_name, pe_type, seq_lens, decode_steps=32):
    print(f"\n--- Decode throughput: {model_name} ({pe_type}) ---")
    rows = []

    for seq_len in seq_lens:
        try:
            input_ids = build_ids(tokenizer, seq_len)
            eos = tokenizer.eos_token_id or 0

            # Warmup
            with torch.inference_mode():
                out = model(input_ids=input_ids, use_cache=True, return_dict=True, output_attentions=False)
                pkv = out.past_key_values
                cur = torch.tensor([[eos]], dtype=torch.long, device=DEVICE)
                for _ in range(4):
                    out = model(input_ids=cur, past_key_values=pkv, use_cache=True, return_dict=True, output_attentions=False)
                    pkv = out.past_key_values

            # Timed
            input_ids = build_ids(tokenizer, seq_len)
            sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model(input_ids=input_ids, use_cache=True, return_dict=True, output_attentions=False)
                pkv = out.past_key_values
                cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for _ in range(decode_steps):
                    out = model(input_ids=cur, past_key_values=pkv, use_cache=True, return_dict=True, output_attentions=False)
                    pkv = out.past_key_values
                    cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            sync()
            elapsed = (time.perf_counter() - t0) * 1000.0

            decode_ms = elapsed
            tput = decode_steps / (elapsed / 1000.0)

            rows.append({
                "model": model_name, "pe_type": pe_type,
                "seq_len": seq_len, "decode_steps": decode_steps,
                "total_ms": decode_ms, "throughput_tok_s": tput,
            })
            print(f"  seq={seq_len}: {tput:.1f} tok/s  total={decode_ms:.1f}ms")

            del out, pkv
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  seq={seq_len}: FAIL ({str(e)[:60]})")

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0),
        "models": [m["name"] for m in MODELS],
    }
    print(json.dumps(metadata, indent=2))

    all_sink = []
    all_ppl = []
    all_eviction = []
    all_decode = []

    for model_info in MODELS:
        model_name = model_info["name"]
        pe_type = model_info["pe_type"]
        max_pos = model_info["max_pos"]

        print(f"\n{'='*60}")
        print(f"Model: {model_name} ({pe_type})")
        print(f"{'='*60}")

        tokenizer, model = load_model(model_name)

        # Seq lens that fit
        sink_seq_lens = [s for s in [128, 256, 512] if s <= max_pos]
        ppl_seq_lens = [s for s in [128, 256, 512, 768] if s <= max_pos]
        decode_seq_lens = [s for s in [128, 512] if s + 64 <= max_pos]

        # 1. Attention sink
        sink_df = measure_attention_sink(model, tokenizer, model_name, pe_type, sink_seq_lens)
        all_sink.append(sink_df)

        # 2. Perplexity
        ppl_df = measure_perplexity(model, tokenizer, model_name, pe_type, ppl_seq_lens)
        all_ppl.append(ppl_df)

        # 3. Eviction tolerance
        eviction_df = measure_eviction_tolerance(model, tokenizer, model_name, pe_type, seq_len=512)
        all_eviction.append(eviction_df)

        # 4. Decode throughput
        decode_df = measure_decode_throughput(model, tokenizer, model_name, pe_type, decode_seq_lens)
        all_decode.append(decode_df)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    # Save results
    sink_all = pd.concat(all_sink, ignore_index=True)
    ppl_all = pd.concat(all_ppl, ignore_index=True)
    eviction_all = pd.concat(all_eviction, ignore_index=True)
    decode_all = pd.concat(all_decode, ignore_index=True)

    sink_all.to_csv(os.path.join(RESULTS_DIR, "attention_sink.csv"), index=False)
    ppl_all.to_csv(os.path.join(RESULTS_DIR, "perplexity.csv"), index=False)
    eviction_all.to_csv(os.path.join(RESULTS_DIR, "eviction_tolerance.csv"), index=False)
    decode_all.to_csv(os.path.join(RESULTS_DIR, "decode_throughput.csv"), index=False)

    with open(os.path.join(RESULTS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    print("\n--- Attention sink (mean across layers) ---")
    sink_summary = sink_all.groupby(["model", "pe_type", "seq_len"])[
        ["sink_share_first_4", "boost_first_4"]
    ].mean().round(4)
    print(sink_summary.to_string())

    print("\n--- Perplexity ---")
    print(ppl_all[["model", "pe_type", "seq_len", "perplexity"]].to_string(index=False))

    print("\n--- Eviction tolerance ---")
    print(eviction_all[["model", "pe_type", "policy", "ppl", "ppl_ratio"]].to_string(index=False))

    print("\n--- Decode throughput ---")
    print(decode_all[["model", "pe_type", "seq_len", "throughput_tok_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
