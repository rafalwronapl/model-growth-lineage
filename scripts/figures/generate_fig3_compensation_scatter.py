"""Generate Figure 3: Parent vs. copy downstream compensation scatter (A3 & A3Q3)."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A3_PATH = ROOT / "analysis" / "atlas" / "heavy_1110" / "A3" / "result.json"
A3Q3_PATH = ROOT / "analysis" / "atlas" / "heavy_1110" / "A3_qwen3" / "result.json"
OUT_PDF = Path(__file__).resolve().with_name("fig3_compensation_scatter.pdf")


def load_included(path, model_name):
    data = json.loads(path.read_text(encoding="utf-8"))
    cells = [dict(c, model=model_name) for c in data["cells"] if c.get("included")]
    return cells, data["tests"]


def main():
    c25, t25 = load_included(A3_PATH, "Qwen2.5")
    c3, t3 = load_included(A3Q3_PATH, "Qwen3")
    all_cells = c25 + c3
    assert len(c25) == 27 and len(c3) == 11, (len(c25), len(c3))

    # Identify all dual-class neurons (evaluated in two opposing classes)
    by_neuron = {}
    for c in all_cells:
        by_neuron.setdefault((c["model"], c["pair"]), []).append(c)
    dual_pairs = {k: sorted(v, key=lambda x: x["cls"]) for k, v in by_neuron.items() if len(v) == 2}
    assert len(dual_pairs) == 7, f"Expected 7 dual-class neurons, got {len(dual_pairs)}"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.2,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.14, 1.0]})

    # ------------------------------------------------------------------
    # Panel A: Full Parent gamma vs Child gamma scatter (38 cells)
    # ------------------------------------------------------------------
    grid = np.linspace(-0.70, 2.05, 200)
    ax1.fill_between(grid, grid - 0.10, grid + 0.10, color="#888888", alpha=0.11, zorder=1,
                     label="±0.10 agreement band")
    ax1.plot(grid, grid, linestyle="--", color="#222222", lw=1.1, zorder=2, label="Identity (y = x)")
    ax1.axhline(0, color="#bbbbbb", lw=0.7, zorder=0)
    ax1.axvline(0, color="#bbbbbb", lw=0.7, zorder=0)

    # Split into interior vs L63 points
    q25_int = [c for c in c25 if c["layer"] != 63]
    q3_int = [c for c in c3 if c["layer"] != 63]
    l63_all = [c for c in all_cells if c["layer"] == 63]
    assert len(l63_all) == 6

    ax1.scatter([c["r_parent"] for c in q25_int], [c["r_copy"] for c in q25_int],
                s=44, marker="o", color="#1f77b4", edgecolor="white", linewidth=0.7, alpha=0.92, zorder=4,
                label="Qwen2.5 L56–62 (n = 24)")
    ax1.scatter([c["r_parent"] for c in q3_int], [c["r_copy"] for c in q3_int],
                s=46, marker="s", color="#2ca02c", edgecolor="white", linewidth=0.7, alpha=0.92, zorder=4,
                label="Qwen3 L58–62 (n = 8)")
    ax1.scatter([c["r_parent"] for c in l63_all], [c["r_copy"] for c in l63_all],
                s=60, marker="D", color="#ff7f0e", edgecolor="#662200", linewidth=0.8, zorder=6,
                label="Last layer L63 (n = 6)")

    # Connect opposing classes for the 7 dual-class neurons: arrow from cls[1] -> cls[0]
    # (male -> female, yes -> no) so sign of Δγ = γ[0] - γ[1] matches arrow direction
    arc_rads = {
        ("Qwen2.5", "L44N4272"): -0.18,
        ("Qwen3", "L38N11529"): 0.22,
        ("Qwen2.5", "L46N8225"): 0.24,
        ("Qwen2.5", "L43N7386"): -0.24,
        ("Qwen2.5", "L45N2127"): -0.22,
        ("Qwen2.5", "L44N5553"): 0.30,
        ("Qwen2.5", "L46N3233"): 0.25,
    }
    for key, cs in dual_pairs.items():
        c_to, c_from = cs[0], cs[1]
        is_exc = (key[1] == "L46N3233")
        col = "#7f7f7f" if is_exc else "#c51b7d"
        ls = ":" if is_exc else "-"
        rad = arc_rads[key]
        arr = FancyArrowPatch(
            (c_from["r_parent"], c_from["r_copy"]),
            (c_to["r_parent"], c_to["r_copy"]),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=col, linestyle=ls, linewidth=1.35, alpha=0.88, zorder=5,
            shrinkA=4, shrinkB=4
        )
        ax1.add_patch(arr)

    # Key annotations in Panel A
    ax1.annotate("L44N4272\n(male → female)", xy=(0.14, 0.43), xytext=(-0.57, 0.64),
                 fontsize=7.2, color="#8e0152", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#8e0152", lw=0.85, alpha=0.85))
    ax1.annotate("L38N11529\n(Qwen3, male → female)", xy=(0.24, -0.03), xytext=(-0.08, -0.54),
                 fontsize=7.2, color="#8e0152", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#8e0152", lw=0.85, alpha=0.85))
    ax1.annotate("L45N2127 (yes)", xy=(1.396, 1.837), xytext=(0.76, 1.82),
                 fontsize=7.1, color="#333333",
                 arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8))

    # Zoomed inset near (0, 0) for L63 + L46N3233
    ax_ins = ax1.inset_axes([0.62, 0.13, 0.35, 0.31])
    ax_ins.plot([-0.04, 0.03], [-0.04, 0.03], "--", color="#222222", lw=0.8, zorder=1)
    ax_ins.axhline(0, color="#cccccc", lw=0.6, zorder=0)
    ax_ins.axvline(0, color="#cccccc", lw=0.6, zorder=0)
    for c in l63_all:
        ax_ins.scatter([c["r_parent"]], [c["r_copy"]], s=36, marker="D",
                       color="#ff7f0e", edgecolor="#662200", linewidth=0.7, zorder=4)
    l46 = dual_pairs[("Qwen2.5", "L46N3233")]
    ax_ins.scatter([x["r_parent"] for x in l46], [x["r_copy"] for x in l46],
                   s=28, marker="o", color="#1f77b4", edgecolor="white", linewidth=0.6, zorder=5)
    ax_ins.plot([l46[1]["r_parent"], l46[0]["r_parent"]],
                [l46[1]["r_copy"], l46[0]["r_copy"]], color="#7f7f7f", ls=":", lw=1.1, zorder=4)
    ax_ins.set_xlim(-0.030, 0.020)
    ax_ins.set_ylim(-0.025, 0.017)
    ax_ins.set_xticks([-0.02, 0.0, 0.02])
    ax_ins.set_yticks([-0.02, 0.0, 0.01])
    ax_ins.tick_params(labelsize=6.3)
    ax_ins.set_title("Zoom: L63 & L46N3233", fontsize=7.0, pad=2)
    ax_ins.text(-0.028, 0.0085, "L46N3233", fontsize=6.4, color="#1f77b4", fontweight="bold")
    ax_ins.text(0.003, -0.014, "L63 (n=6)\n|γ|≤0.013", fontsize=6.4, color="#8c2d04")
    # Draw subtle indicator box on main plot around (0,0)
    ax1.add_patch(Rectangle((-0.055, -0.055), 0.11, 0.11, fill=False, edgecolor="#888888", lw=0.8, ls="-"))

    stats_txt = (f"Qwen2.5: r = {t25['pearson']:.3f} (excl. L63: 0.949)\n"
                 f"Qwen3:   r = {t3['pearson']:.3f} (excl. L63: 0.971)")
    ax1.text(0.03, 0.97, stats_txt, transform=ax1.transAxes, va="top", ha="left",
             fontsize=7.2, bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92))

    # Legend with dual-class arrow proxy
    handles, labels = ax1.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#c51b7d", lw=1.4, marker=">", markersize=4.5,
                          label="Opposing-class shift (7 dual neurons)"))
    ax1.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.015, 0.855),
               fontsize=6.7, frameon=True, framealpha=0.93, borderpad=0.35, labelspacing=0.3)

    ax1.set_xlim(-0.62, 1.62)
    ax1.set_ylim(-0.68, 2.04)
    ax1.set_xlabel("Parent compensation ratio γ", fontsize=9.2)
    ax1.set_ylabel("Child copy compensation ratio γ", fontsize=9.2)
    ax1.set_title("A. Parent vs. copy compensation across all 38 cells", fontsize=10, fontweight="bold", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel B: Cross-class shift Δγ_parent vs Δγ_copy (7 dual neurons)
    # ------------------------------------------------------------------
    # Shaded concordant quadrants
    ax2.fill_between([0, 1.78], 0, 1.78, color="#2ca02c", alpha=0.06, zorder=0)
    ax2.fill_between([-0.62, 0], -1.18, 0, color="#2ca02c", alpha=0.06, zorder=0)
    ax2.axhline(0, color="#666666", lw=0.85, zorder=1)
    ax2.axvline(0, color="#666666", lw=0.85, zorder=1)
    g2 = np.linspace(-0.62, 1.78, 100)
    ax2.plot(g2, g2, "--", color="#222222", lw=1.1, zorder=2, label="Identity (y = x)")

    label_offsets = {
        "L44N4272": (-14, -4, "right"),
        "L38N11529": (-12, -12, "right"),
        "L46N8225": (9, -11, "left"),
        "L44N5553": (-9, 10, "right"),
        "L46N3233": (12, -16, "left"),
        "L43N7386": (10, 4, "left"),
        "L45N2127": (10, -4, "left"),
    }
    concordant = 0
    for (model, pair), cs in sorted(dual_pairs.items()):
        # cs[0] is 'female' or 'no', cs[1] is 'male' or 'yes'
        dp = cs[0]["r_parent"] - cs[1]["r_parent"]
        dc = cs[0]["r_copy"] - cs[1]["r_copy"]
        same_sign = (dp * dc > 0)
        if same_sign:
            concordant += 1
        marker = "s" if model == "Qwen3" else "o"
        color = "#d62728" if not same_sign else ("#2ca02c" if model == "Qwen3" else "#1f77b4")
        ax2.scatter([dp], [dc], s=62, marker=marker, color=color, edgecolor="white" if same_sign else "#111111",
                    linewidth=0.9, zorder=5)
        dx, dy, ha = label_offsets[pair]
        tag = f"{pair}\n({cs[0]['task']})"
        if not same_sign:
            tag = f"{pair} (gap ≈ 0)"
        ax2.annotate(tag, xy=(dp, dc), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va="center", fontsize=7.3,
                     color="#b2182b" if not same_sign else "#222222",
                     fontweight="bold" if pair in ("L44N4272", "L38N11529", "L46N3233") else "normal",
                     arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))

    assert concordant == 6, concordant
    ax2.text(0.04, 0.95, "6/7 neurons match\nbetween-class shift sign\n(shaded: same-sign quadrants)",
             transform=ax2.transAxes, va="top", ha="left", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cccccc", alpha=0.92))

    legend2 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=7, label="Qwen2.5 concordant (5/6)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#2ca02c", markersize=6.8, label="Qwen3 concordant (1/1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markeredgecolor="#111111", markersize=7,
               label="Exception: L46N3233 (1/7)"),
    ]
    ax2.legend(handles=legend2, loc="lower right", fontsize=7.1, frameon=True, framealpha=0.93)

    ax2.set_xlim(-0.58, 1.72)
    ax2.set_ylim(-1.14, 1.72)
    ax2.set_xlabel("Parent cross-class shift Δγ (cls A − cls B)", fontsize=9.2)
    ax2.set_ylabel("Child cross-class shift Δγ (cls A − cls B)", fontsize=9.2)
    ax2.set_title("B. Within-neuron class specificity (7 dual-class neurons)", fontsize=10, fontweight="bold", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.24)
    plt.savefig(OUT_PDF, dpi=300)
    plt.close()
    print(f"Saved {OUT_PDF} ({len(all_cells)} cells, {len(dual_pairs)} dual-class neurons, {concordant}/7 concordant)")


if __name__ == "__main__":
    main()
