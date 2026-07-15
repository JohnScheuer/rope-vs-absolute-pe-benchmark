import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

os.makedirs("plots", exist_ok=True)

sink = pd.read_csv("results/attention_sink.csv")
ppl = pd.read_csv("results/perplexity.csv")
eviction = pd.read_csv("results/eviction_tolerance.csv")

COLORS = {"absolute": "#E74C3C", "rope": "#2ECC71"}

# Plot 1: Sink strength comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
agg = sink.groupby(["pe_type", "seq_len"])[["sink_share_first_4", "boost_first_4"]].mean().reset_index()

for ax, col, label in zip(axes,
    ["sink_share_first_4", "boost_first_4"],
    ["Attention mass on first 4 tokens", "Boost over uniform baseline"]):
    for pe in ["absolute", "rope"]:
        sub = agg[agg["pe_type"] == pe].sort_values("seq_len")
        ax.plot(sub["seq_len"], sub[col], marker="o", linewidth=2,
                color=COLORS[pe], label=pe)
    ax.set_xlabel("Sequence length")
    ax.set_ylabel(label)
    ax.set_title(label)
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.suptitle("Attention Sink: Absolute PE vs RoPE", y=1.02)
plt.tight_layout()
plt.savefig("plots/sink_comparison.png", dpi=180, bbox_inches="tight")
plt.close()
print("plot: plots/sink_comparison.png")

# Plot 2: Perplexity comparison
fig, ax = plt.subplots(figsize=(10, 6))
for pe in ["absolute", "rope"]:
    sub = ppl[ppl["pe_type"] == pe].sort_values("seq_len")
    ax.plot(sub["seq_len"], sub["perplexity"], marker="o", linewidth=2,
            color=COLORS[pe], label=pe)
ax.set_xlabel("Sequence length")
ax.set_ylabel("Perplexity")
ax.set_title("Perplexity vs context length: Absolute PE vs RoPE")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("plots/perplexity_comparison.png", dpi=180, bbox_inches="tight")
plt.close()
print("plot: plots/perplexity_comparison.png")

# Plot 3: Eviction tolerance
fig, ax = plt.subplots(figsize=(12, 6))
for _, r in eviction.iterrows():
    if r["policy"] == "full":
        continue
    marker = "o" if "sliding" in r["policy"] else "s"
    color = COLORS[r["pe_type"]]
    alpha = 0.6 if "sliding" in r["policy"] else 1.0
    ax.scatter(r["budget"], r["ppl_ratio"], s=100,
               color=color, marker=marker, alpha=alpha)
    ax.annotate(f"{r['pe_type']}\n{r['policy']}", (r["budget"], r["ppl_ratio"]),
                textcoords="offset points", xytext=(5, 5), fontsize=7)

ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("Cache budget (tokens)")
ax.set_ylabel("PPL ratio vs full (lower = better)")
ax.set_title("KV-Cache eviction tolerance: Absolute PE vs RoPE")
ax.grid(True, alpha=0.3)
ax.set_yscale("log")

from matplotlib.lines import Line2D
legend = [
    Line2D([0], [0], color=COLORS["absolute"], marker="o", label="Absolute sliding"),
    Line2D([0], [0], color=COLORS["absolute"], marker="s", label="Absolute sink+window"),
    Line2D([0], [0], color=COLORS["rope"], marker="o", label="RoPE sliding"),
    Line2D([0], [0], color=COLORS["rope"], marker="s", label="RoPE sink+window"),
]
ax.legend(handles=legend)
plt.tight_layout()
plt.savefig("plots/eviction_tolerance.png", dpi=180, bbox_inches="tight")
plt.close()
print("plot: plots/eviction_tolerance.png")

print("\n=== Summary ===")
print("\nSink strength at seq=512:")
for pe in ["absolute", "rope"]:
    sub = sink[(sink["pe_type"] == pe) & (sink["seq_len"] == 512)]
    print(f"  {pe}: mean sink_4={sub['sink_share_first_4'].mean():.4f}  boost={sub['boost_first_4'].mean():.2f}x")
