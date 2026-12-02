import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4))

def plot_map(ax, child_layers, parent_layers, title, n_child, n_parent,
             highlight_x=None, highlight_label=None, extra_line=None):
    ax.scatter(child_layers, parent_layers, s=16, color="#1f77b4", zorder=3, label="Weight map (same-index)")
    if highlight_x is not None:
        ax.axvspan(highlight_x[0], highlight_x[1], color="#d62728", alpha=0.14, zorder=1, label=highlight_label)
    if extra_line is not None:
        cx, py, lbl = extra_line
        ax.plot(cx, py, linestyle="--", color="#d62728", linewidth=1.4, zorder=2, label=lbl)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    ax.set_xlim(-1, n_child)
    ax.set_ylim(-1, n_parent)
    ax.set_xlabel("Child layer index", fontsize=8.8)
    ax.set_ylabel("Best-matching parent layer", fontsize=8.8)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if highlight_x is not None or extra_line is not None:
        ax.legend(loc="lower right", fontsize=7.2, frameon=True)

# 1. Mistral-7B -> SOLAR-10.7B (32 -> 48)
c1 = list(range(0, 24)) + list(range(24, 48))
p1 = list(range(0, 24)) + list(range(8, 32))
plot_map(axes[0, 0], c1, p1, "Mistral-7B -> SOLAR-10.7B\n(positive control; cos >= 0.75)", 48, 32)

# 2. Qwen2.5 14B -> 32B (48 -> 64)
c2 = list(range(0, 16)) + list(range(16, 32)) + list(range(32, 48)) + list(range(48, 64))
p2 = list(range(0, 16)) + list(range(16, 32)) + list(range(16, 32)) + list(range(32, 48))
plot_map(axes[0, 1], c2, p2, "Qwen2.5 14B -> 32B\n(duplicated 16-31; width x2)", 64, 48,
         highlight_x=(53.5, 63.5), highlight_label="Tested top block (L54-63)")

# 3. Qwen3 14B -> 32B (40 -> 64)
c3 = list(range(0, 8)) + list(range(8, 32)) + list(range(32, 56)) + list(range(56, 64))
p3 = list(range(0, 8)) + list(range(8, 32)) + list(range(8, 32)) + list(range(32, 40))
plot_map(axes[0, 2], c3, p3, "Qwen3 14B -> 32B\n(duplicated 8-31; partial twin)", 64, 40,
         highlight_x=(55.5, 63.5), highlight_label="Tested top block (L56-63)")

# 4. Qwen3.5 9B -> 27B (32 -> 64)
c4 = list(range(0, 24)) + list(range(24, 40)) + list(range(40, 56)) + list(range(56, 64))
p4 = list(range(0, 24)) + list(range(8, 24)) + list(range(8, 24)) + list(range(24, 32))
plot_map(axes[1, 0], c4, p4, "Qwen3.5 9B -> 27B\n(triple block 8-23; cos 0.10-0.54)", 64, 32,
         highlight_x=(55.5, 63.5), highlight_label="Tested top block (L56-63)")
axes[1, 0].scatter([33], [17], color="#ff7f0e", s=55, marker="*", zorder=5)
axes[1, 0].annotate("N6343\n(L17->L33)", xy=(33, 17), xytext=(15, 25),
                    arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.0), fontsize=7.5, color="#cc5500")

# 5. Yi-6B -> Yi-9B (32 -> 48)
c5 = list(range(0, 24)) + list(range(24, 48))
p5 = list(range(0, 24)) + list(range(8, 32))
c5_prod = list(range(0, 28)) + list(range(28, 48))
p5_prod = list(range(0, 28)) + list(range(12, 32))
plot_map(axes[1, 1], c5, p5, "Yi-6B -> Yi-9B\n(4-layer seam diff: 24-27)", 48, 32,
         highlight_x=(23.5, 27.5), highlight_label="Seam mismatch (4 layers)",
         extra_line=(c5_prod, p5_prod, "Producer claim (12-28)"))

# 6. Falcon3-7B -> Falcon3-10B (28 -> 40)
c6 = list(range(0, 20)) + [20, 31] + list(range(32, 40))
p6 = list(range(0, 20)) + [19, 20] + list(range(20, 28))
plot_map(axes[1, 2], c6, p6, "Falcon3-7B -> Falcon3-10B\n(L21-30 not same-index copies)", 40, 28,
         highlight_x=(20.5, 30.5), highlight_label="Uncopied L21-30 (cos <= 0.009)")

plt.tight_layout()
plt.savefig("fig1_lineage_maps.pdf", dpi=300)
plt.close()
