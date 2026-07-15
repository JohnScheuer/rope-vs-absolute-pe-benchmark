"""
Masked-key ablation for RoPE vs Absolute PE.

Instead of truncating input (which corrupts positional encodings),
we use attention_mask to block access to specific key positions
while keeping the full sequence and positions intact.

This is the correct way to simulate KV-cache eviction.
"""

import gc
import json
import math
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda"
DTYPE = torch.float16
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

NATURAL_TEXT = (
    "In a long technical discussion about artificial intelligence, researchers "
    "analyze how language models process information, how attention mechanisms "
    "work, and how memory systems affect inference performance. They compare "
    "latency, throughput, cache policies, and routing effects across "
    "different workloads while carefully measuring the contribution of each token "
    "position to the final output distribution. "
)

MODELS = [
    {"name": "gpt2-medium", "pe_type": "absolute", "max_pos": 1024},
    {"name": "Qwen/Qwen2-0.5B", "pe_type": "rope", "max_pos": 32768},
]

PREFIX_LEN = 512
EVAL_TAIL = 64


def sync():
    torch.cuda.synchronize()


def load_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=DTYPE, trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=DTYPE, trust_remote_code=True,
        )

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


def make_attention_mask(seq_len, masked_positions):
    """
    Create attention mask: 1 = keep, 0 = masked.
    masked_positions: set of sequence positions to block.
    """
    mask = torch.ones((1, seq_len), dtype=torch.long, device=DEVICE)
    for pos in masked_positions:
        if 0 <= pos < seq_len:
            mask[0, pos] = 0
    return mask


def compute_tail_ppl(model, input_ids, attention_mask, tail_window):
    """Compute perplexity over the last tail_window tokens."""
    seq_len = input_ids.shape[1]

    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )

    logits = out.logits.float()

    tail_start = max(0, seq_len - tail_window - 1)
    shift_logits = logits[:, tail_start:-1, :].contiguous()
    shift_labels = input_ids[:, tail_start + 1:].contiguous()

    token_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    )

    mean_loss = token_losses.mean().item()
    ppl = math.exp(mean_loss)
    return ppl, mean_loss


def run_ablation(model, tokenizer, model_name, pe_type, seq_len, tail_window):
    print(f"\n--- Masked-key ablation: {model_name} ({pe_type}) seq={seq_len} ---")
    rows = []

    input_ids = build_ids(tokenizer, seq_len)

    # Baseline: no masking
    full_mask = torch.ones((1, seq_len), dtype=torch.long, device=DEVICE)
    baseline_ppl, baseline_loss = compute_tail_ppl(model, input_ids, full_mask, tail_window)
    print(f"  baseline: ppl={baseline_ppl:.4f}")

    rows.append({
        "model": model_name, "pe_type": pe_type, "seq_len": seq_len,
        "mask_name": "baseline", "mask_group": "baseline",
        "mask_size": 0,
        "tail_ppl": baseline_ppl, "ppl_ratio": 1.0,
    })

    # Mask specs
    specs = []

    # Sink masks
    for k in [1, 4, 8]:
        specs.append({
            "mask_name": f"first_{k}",
            "mask_group": "sink",
            "positions": set(range(k)),
            "mask_size": k,
        })

    # Middle masks
    for k in [4, 8]:
        start = max(0, (seq_len // 2) - (k // 2))
        specs.append({
            "mask_name": f"middle_{k}",
            "mask_group": "middle",
            "positions": set(range(start, start + k)),
            "mask_size": k,
        })

    # Recent masks (just before tail window)
    for k in [4, 8]:
        start = max(0, seq_len - tail_window - k)
        specs.append({
            "mask_name": f"recent_{k}",
            "mask_group": "recent",
            "positions": set(range(start, start + k)),
            "mask_size": k,
        })

    # Random masks (3 trials)
    import random
    rng = random.Random(42 + seq_len)
    for k in [4, 8]:
        max_start = max(1, seq_len - tail_window - k - 1)
        for trial in range(3):
            start = rng.randint(1, max_start)
            specs.append({
                "mask_name": f"random_{k}_t{trial}",
                "mask_group": f"random_{k}",
                "positions": set(range(start, start + k)),
                "mask_size": k,
            })

    for spec in specs:
        attn_mask = make_attention_mask(seq_len, spec["positions"])
        ppl, loss = compute_tail_ppl(model, input_ids, attn_mask, tail_window)

        rows.append({
            "model": model_name, "pe_type": pe_type, "seq_len": seq_len,
            "mask_name": spec["mask_name"],
            "mask_group": spec["mask_group"],
            "mask_size": spec["mask_size"],
            "tail_ppl": ppl,
            "ppl_ratio": ppl / baseline_ppl,
        })

        print(
            f"  {spec['mask_name']:20s}: ppl={ppl:.4f}  ratio={ppl/baseline_ppl:.4f}"
        )

    return pd.DataFrame(rows)


def main():
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0),
        "prefix_len": PREFIX_LEN,
        "eval_tail": EVAL_TAIL,
    }
    print(json.dumps(metadata, indent=2))

    all_rows = []

    for model_info in MODELS:
        model_name = model_info["name"]
        pe_type = model_info["pe_type"]

        tokenizer, model = load_model(model_name)

        df = run_ablation(
            model, tokenizer, model_name, pe_type,
            seq_len=PREFIX_LEN, tail_window=EVAL_TAIL,
        )
        all_rows.append(df)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    result = pd.concat(all_rows, ignore_index=True)
    result.to_csv(os.path.join(RESULTS_DIR, "masked_key_ablation.csv"), index=False)

    with open(os.path.join(RESULTS_DIR, "ablation_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Aggregate random trials
    agg_rows = []
    for (model_name, pe_type), sub in result.groupby(["model", "pe_type"]):
        fixed = sub[~sub["mask_group"].str.startswith("random_")].copy()
        agg_rows.append(fixed)

        for group in ["random_4", "random_8"]:
            g = sub[sub["mask_group"] == group]
            if len(g) > 0:
                agg_rows.append(pd.DataFrame([{
                    "model": model_name, "pe_type": pe_type,
                    "seq_len": PREFIX_LEN,
                    "mask_name": f"{group}_mean",
                    "mask_group": group,
                    "mask_size": int(g["mask_size"].iloc[0]),
                    "tail_ppl": g["tail_ppl"].mean(),
                    "ppl_ratio": g["ppl_ratio"].mean(),
                }]))

    agg = pd.concat(agg_rows, ignore_index=True)
    agg.to_csv(os.path.join(RESULTS_DIR, "masked_key_ablation_agg.csv"), index=False)

    # Summary comparison
    print(f"\n{'='*60}")
    print("COMPARISON: Absolute PE vs RoPE")
    print(f"{'='*60}")

    comparison_masks = ["first_4", "first_8", "middle_4", "middle_8", "recent_4", "recent_8"]
    for mask_name in comparison_masks:
        abs_row = agg[(agg["pe_type"] == "absolute") & (agg["mask_name"] == mask_name)]
        rope_row = agg[(agg["pe_type"] == "rope") & (agg["mask_name"] == mask_name)]

        if len(abs_row) > 0 and len(rope_row) > 0:
            abs_ratio = abs_row["ppl_ratio"].values[0]
            rope_ratio = rope_row["ppl_ratio"].values[0]
            print(
                f"  {mask_name:15s}: "
                f"absolute={abs_ratio:.4f}  "
                f"rope={rope_ratio:.4f}  "
                f"diff={abs_ratio - rope_ratio:+.4f}"
            )

    print(f"\nSaved: {RESULTS_DIR}/masked_key_ablation.csv")


if __name__ == "__main__":
    main()
