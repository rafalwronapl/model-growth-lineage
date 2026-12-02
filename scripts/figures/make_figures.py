"""Build the three new vector figures. Pass the pinned public checkout for the clone data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import binomtest


HERE = Path(__file__).resolve().parent
BLUE = "#155b77"
OCHRE = "#a05519"
GRAY = "#51606c"
TEAL = "#13736d"


def geometry():
    fig, ax = plt.subplots(figsize=(7.1, 3.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    def block(x, y, width, label, fill):
        ax.add_patch(Rectangle((x, y), width, 11, fc=fill, ec="white", lw=1.5))
        ax.text(x + width / 2, y + 5.5, label, ha="center", va="center", fontsize=9)
    ax.text(0, 97, "A   Depth copies in Yi and SOLAR", weight="bold", color=BLUE)
    ax.text(0, 80, "Parent", va="center")
    ax.text(0, 61, "Child", va="center")
    fills = ["#e6eaed", "#b4d7da", "#e7d6bc"]
    block(15, 75, 14, "0–7", fills[0])
    block(29, 75, 28, "8–23", fills[1])
    block(57, 75, 14, "24–31", fills[2])
    block(15, 56, 14, "0–7", fills[0])
    block(29, 56, 28, "8–23  ·  early", fills[1])
    block(57, 56, 28, "24–39  ·  late", fills[1])
    block(85, 56, 14, "40–47", fills[2])
    ax.axhline(46, color="#ccd3d6", lw=.8)
    ax.text(0, 35, "B   Width copies within a single Qwen3 layer", weight="bold", color=BLUE)
    ax.text(1, 15, "14B parent\nL39 · index 6665", va="center", fontsize=9.5)
    for y in [23, 8]:
        ax.annotate("", (49, y), (31, 16), arrowprops={"arrowstyle":"->", "color":GRAY})
    ax.text(51, 23, "32B · L63 · old slot 6665", va="center", fontsize=9)
    ax.text(51, 8, "32B · L63 · twin 24073", va="center", fontsize=9)
    ax.text(99, 23, "+0.057 logits", ha="right", va="center", color=OCHRE, fontsize=9)
    ax.text(99, 8, "−0.471 logits", ha="right", va="center", color=BLUE, fontsize=9)
    fig.savefig(HERE / "geometry.pdf", bbox_inches="tight")
    plt.close(fig)


def screens():
    groups = ["Qwen2.5 retrospective", "Qwen3 retrospective", "Qwen2.5 prospective"]
    by_group = [[(15,15),(7,15),(3,12)],[(17,18),(14,18),(13,15)],[(21,21),(12,21),(7,17)]]
    fig, axes = plt.subplots(1, 3, figsize=(7.4,2.45), sharey=True)
    for column, (ax, name) in enumerate(zip(axes, ["Sign / sign hit","Confirmation precision","Child-screen recall"])):
        ax.set_title(name, fontsize=9.5, weight="bold", pad=9)
        for idx, group in enumerate(by_group):
            k, n = group[column]
            val = k/n
            lo, hi = binomtest(k,n).proportion_ci()
            ax.plot([lo,hi],[2-idx]*2,lw=2,color=BLUE)
            ax.plot(val,2-idx,"o",ms=5,color=TEAL)
            ax.text(.5,2-idx+.19,f"{k}/{n}",ha="center",fontsize=8)
        ax.set_xlim(-.04,1.04)
        ax.set_ylim(-.35,2.52)
        ax.set_xticks([0,.5,1.0], ["0","0.5","1"])
        ax.tick_params(length=0, labelsize=8, pad=4)
        ax.grid(axis="x", linestyle=":",alpha=.4)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
    axes[0].set_yticks([2,1,0],groups)
    fig.tight_layout(w_pad=1)
    fig.savefig(HERE / "screens.pdf",bbox_inches="tight")
    plt.close(fig)


def matched_responses(public):
    from statistics import correlation
    result = public / "results/controls_a3/WYNIK_NORMMATCHED_SHARED.json"
    cells = json.loads(result.read_text(encoding="utf-8"))["cells"]
    panels = [
        ("Neuron / copy", "g_par_exact", "g_chi_exact"),
        ("Matched / matched", "g_par_ctrl", "g_chi_ctrl"),
        ("Neuron / matched", "g_par_exact", "g_chi_ctrl"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.75), sharex=True, sharey=True)
    for ax, (title, parent_key, child_key) in zip(axes, panels):
        x = [c[parent_key] for c in cells]
        y = [c[child_key] for c in cells]
        ax.plot([-.55, 1.9], [-.55, 1.9], "--", color="#aab4ba", lw=1)
        ax.scatter(x, y, s=22, alpha=.72, c=BLUE, edgecolors="white", linewidths=.35)
        ax.set_title(title, fontsize=9.5, weight="bold")
        ax.text(.05,.92, f"r = {correlation(x,y):.3f}", transform=ax.transAxes, fontsize=9)
        ax.set_xlim(-.55,1.9)
        ax.set_ylim(-.55,1.9)
        ax.set_xticks([0,.5,1,1.5])
        ax.tick_params(labelsize=8, length=2)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_aspect("equal",adjustable="box")
    axes[0].set_ylabel("Child compensation γ",fontsize=9)
    fig.supxlabel("Parent compensation γ",fontsize=9)
    fig.tight_layout(w_pad=1.1)
    fig.savefig(HERE/"matched_responses.pdf", bbox_inches="tight")
    plt.close(fig)


def clone_cases(public):
    path = public / "results/midblock_solar/WYNIK_MIDBLOCK_SOLAR.json"
    cases = [p for p in json.loads(path.read_text(encoding="utf-8"))["pairs"]
             if p["pair_id"].split("_")[0] in {"P01","P05","P13","P15"}]
    assert len(cases)==4
    fig, axes = plt.subplots(1,4,figsize=(7.3,2.5),sharey=True)
    for ax,pair in zip(axes,cases):
        for j,(key,c) in enumerate(zip(["parent_test","child_clone_1","child_clone_2","child_joint"],[GRAY,TEAL,OCHRE,BLUE])):
            effect = pair[key]["d"]
            ax.plot([0,effect],[3-j]*2,color=c, lw=1.6)
            ax.plot(effect,3-j,"o",color=c,ms=5)
        ax.axvline(0,color="#354048",lw=.8,zorder=0)
        ax.set_title(pair["pair_id"].split("_")[0],fontsize=10,weight="bold")
        ax.set_xlim(-.90,.32)
        ax.set_ylim(-.5,3.55)
        ax.set_xticks([-.8,-.4,0,.2],["−0.8","−0.4","0","0.2"])
        ax.tick_params(length=0,labelsize=8)
        ax.spines[["top","left","right"]].set_visible(False)
    axes[0].set_yticks([3,2,1,0],["Parent","Early","Late","Joint"])
    fig.supxlabel("Change in target-class logit margin",fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE/"clone_cases.pdf",bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_checkout",type=Path)
    args=parser.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42})
    geometry()
    screens()
    clone_cases(args.public_checkout)
    matched_responses(args.public_checkout)
