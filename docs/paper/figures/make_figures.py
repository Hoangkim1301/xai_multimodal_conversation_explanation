"""Two figures for the SIMXAI late-breaking-work paper, drawn at final print width (6.3 in).

fig-system-eval.pdf   system flow with the two scoring layers marked where they read
fig-per-tool.pdf      per-tool judge results (data: docs/paper/per-tool-judges.json)

Usage:  python make_figures.py <out_dir>      (writes PDF for LaTeX and a PNG preview)
Colours: blue = deterministic code checks, orange = language-model judges (validated palette,
CVD dE >= 24); text always uses ink, never the series colour.
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
OUT = pathlib.Path(sys.argv[1])
HERE = pathlib.Path(__file__).resolve().parent
INK, MUTED, GRID = "#1f2937", "#4b5563", "#d1d5db"
BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUE_L, ORANGE_L = "#dbeafe", "#fde5d9"
NEUTRAL = "#f3f4f6"
FS, FS_M = 7.0, 6.6   # all text >= 6.6 pt at print size


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}-preview.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- figure 1: system + scoring
def system_figure():
    W, H = 6.3, 3.4
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-1, 101)
    ax.set_ylim(-3.5, 51.5)
    ax.axis("off")

    def box(x, y, w, h, fc, title, sub):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=1.0",
                                    fc=fc, ec=INK, lw=0.7))
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=FS,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.2, sub, ha="center", va="top", fontsize=FS_M, color=INK,
                linespacing=1.35)

    def arrow(p, q, label=None, ly=0.0):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(
            arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
        if label:
            ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + ly, label, ha="center", va="center",
                    fontsize=FS_M, color=MUTED, style="italic")

    def dot(x, y, color):
        ax.plot([x], [y], marker="o", ms=7.5, mfc=color, mec="white", mew=1.2, zorder=5)

    box(0, 27, 13, 16, NEUTRAL, "User", "question,\nimage or\ntext")
    box(19, 27, 21, 16, "#e8eefb", "Tool-calling LLM", "picks a tool,\nfills arguments,\nwrites the answer")
    box(47, 27, 17, 16, "#fff4cc", "Guard", "model, attachment,\nrequired arguments")
    box(71, 27, 29, 16, "#e3f6ea", "XAI tool", "one of 10 + 1 opt-in;\nmethod fits the modality\n(SHAP, LIME, DiCE,\nGrad-CAM, Polyjuice)")

    arrow((13, 39), (19, 39), "ask", ly=2.2)
    arrow((19, 31), (13, 31), "answer", ly=-2.4)
    arrow((40, 36), (47, 36), "call", ly=2.2)
    arrow((64, 36), (71, 36), "ok", ly=2.2)
    ax.annotate("", xy=(33, 43), xytext=(55, 43), arrowprops=dict(
        arrowstyle="-|>", color=INK, lw=0.8, connectionstyle="arc3,rad=0.42", shrinkA=0, shrinkB=0))
    ax.text(44, 50.0, "refused call: fix it or ask the user", ha="center", va="center",
            fontsize=FS_M, color=MUTED, style="italic")
    ax.plot([85.5, 85.5, 34.5], [27, 23.8, 23.8], color=INK, lw=0.8)
    ax.annotate("", xy=(34.5, 27), xytext=(34.5, 23.8), arrowprops=dict(
        arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(62, 25.1, "tool result (data only)", ha="center", va="center", fontsize=FS_M,
            color=MUTED, style="italic")

    # markers show WHAT each scorer reads: code checks read the tool call, judges read the answer
    dot(43.5, 36, BLUE)
    dot(16, 31, ORANGE)

    def band(y0, y1, fc, edge, title, lines):
        ax.add_patch(FancyBboxPatch((0, y0), 99.5, y1 - y0, boxstyle="round,pad=0.1,rounding_size=0.8",
                                    fc=fc, ec=edge, lw=1.1))
        dot(2.6, y1 - 2.6, edge)
        ax.text(5.2, y1 - 1.2, title, ha="left", va="top", fontsize=FS, fontweight="bold", color=INK)
        for i, ln in enumerate(lines):
            ax.text(5.2, y1 - 5.3 - i * 3.2, ln, ha="left", va="top", fontsize=FS_M, color=INK)

    band(10.2, 21.6, BLUE_L, BLUE, "Code checks (deterministic): read the tool call and the trace",
         ["right tool and arguments, right model, clarify when required, no forbidden tool",
          "244 of 270 scenario-runs pass all twelve checks (90.4%)"])
    band(-2.6, 8.6, ORANGE_L, ORANGE, "Judges (language model): read the answer against the tool result",
         ["78 of 270 answers present scores as causes; 27 are not grounded in the result.",
          "98 of the 244 runs that pass every code check fail at least one judge."])
    save(fig, "fig-system-eval")


# ---------------------------------------------------------------- figure 2: per-tool results
def per_tool_figure():
    rows = json.loads((HERE.parent / "per-tool-judges.json").read_text(encoding="utf-8"))
    W, H = 6.3, 3.6
    fig = plt.figure(figsize=(W, H))
    left, w_ax, gap = 0.335, 0.300, 0.03
    top, bottom = 0.835, 0.15
    axes = [fig.add_axes([left + i * (w_ax + gap), bottom, w_ax, top - bottom]) for i in range(2)]
    n_rows = len(rows)
    ypos = list(range(n_rows))[::-1]
    big = sum(1 for r in rows if r["n"] >= 30)  # n counts scenario-runs (3 passes): 30 = 10 scenarios
    titles = [("Causal over-claim", "answer treats a score as a cause"),
              ("Not grounded", "number or claim not in the tool result")]
    for ai, ax in enumerate(axes):
        for y, r in zip(ypos, rows):
            n = r["n"]
            alpha = 1.0 if n >= 30 else 0.55
            if ai == 0:
                k = r["overclaim_flagged"]
                ax.barh(y, k / n, height=0.55, color=ORANGE, alpha=alpha, lw=0)
                ax.text(k / n + 0.03, y, f"{k}/{n}", va="center", ha="left", fontsize=FS_M, color=INK)
            else:
                k, u = r["grounded_false"], r["grounded_unknown"]
                ax.barh(y, k / n, height=0.55, color=ORANGE, alpha=alpha, lw=0)
                if u > 0:
                    ax.barh(y, u / n, left=k / n, height=0.55, facecolor="white", edgecolor=ORANGE,
                            lw=0.8, hatch="////", alpha=alpha)
                lab = f"{k}/{n}" + (f"  (+{u} unknown)" if u else "")
                ax.text((k + u) / n + 0.03, y, lab, va="center", ha="left", fontsize=FS_M, color=INK)
        ax.axhline(n_rows - big - 0.5, color=GRID, lw=0.8, ls=(0, (3, 2)))
        ax.set_xlim(0, 1.45)
        ax.spines["bottom"].set_bounds(0, 1.0)
        ax.set_ylim(-0.7, n_rows - 0.3)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "50%", "100%"], fontsize=FS_M, color=MUTED)
        ax.tick_params(axis="x", length=2, width=0.6, color=GRID)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.xaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_yticks(ypos if ai == 0 else [])
        x0 = left + ai * (w_ax + gap)
        fig.text(x0, 0.975, titles[ai][0], fontsize=FS, fontweight="bold", color=INK, va="top")
        fig.text(x0, 0.92, titles[ai][1], fontsize=FS_M, color=MUTED, va="top", style="italic")
        if ai == 0:
            ax.set_yticklabels([f"{r['tool']}  ({r['n']})" for r in rows], fontsize=FS_M,
                               family="DejaVu Sans Mono", color=INK)
            ax.tick_params(axis="y", length=0, pad=2)
    fig.legend(handles=[
        Patch(facecolor=ORANGE, edgecolor="none", label="judge found a problem"),
        Patch(facecolor="white", edgecolor=ORANGE, hatch="////", label="judge could not decide (right panel)"),
    ], loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=2, frameon=False, fontsize=FS_M,
        handlelength=1.6, columnspacing=1.6, labelcolor=INK)
    fig.text(0.99, 0.012, "(n) = scenario-runs using the tool.\nBelow dashes: <10 scenarios.",
             fontsize=FS_M, color=MUTED, ha="right", va="bottom", linespacing=1.3)
    save(fig, "fig-per-tool")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    system_figure()
    per_tool_figure()
    print("wrote figures to", OUT)
