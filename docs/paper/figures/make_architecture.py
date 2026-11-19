"""Architecture figure for the SIMXAI LBW paper, drawn at final print size (6.3 in wide)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
W, H = 6.3, 4.0
fig, ax = plt.subplots(figsize=(W, H), dpi=300)
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
INK, MUTED = "#1f2937", "#4b5563"
C_LLM, C_GUARD, C_TOOL, C_XAI, C_USER = "#dbeafe", "#fef3c7", "#dcfce7", "#f3e8ff", "#f3f4f6"
T, B, M = 7.2, 6.4, 5.7   # title, body, mono sizes (pt)

def frame(x, y, w, h, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.9",
                                fc=fc, ec=INK, lw=0.7))

def box(x, y, w, h, fc, title, lines):
    frame(x, y, w, h, fc)
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=T,
            fontweight="bold", color=INK)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 5.4 - i * 3.0, ln, ha="center", va="top", fontsize=B, color=INK)

def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0,
                                mutation_scale=6))

def label(x, y, s, ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=6.0, color=MUTED, style="italic")

# main row
RY, RH = 22, 19
box(0.5, RY, 10.5, RH, C_USER, "User", ["question,", "image or", "text"])
box(15.5, RY, 17, RH, C_LLM, "Tool-calling LLM", ["picks a tool,", "fills arguments,", "writes the", "answer"])
box(38, RY, 12.5, RH, C_GUARD, "Guard", ["model,", "attachment,", "required", "arguments"])
# catalogue
box(15.5, 47.5, 35, 11.5, C_USER, "Uploaded models (catalogue)", ["tabular, text, image (.pkl, .pt)"])

# tools
tx, ty, tw, th = 54.5, 5.0, 29.5, 54.0
frame(tx, ty, tw, th, C_TOOL)
ax.text(tx + tw / 2, ty + th - 1.5, "XAI tools (10 + 1 opt-in)", ha="center", va="top",
        fontsize=T, fontweight="bold", color=INK)
groups = [("Prediction (1)", ["get_prediction", "(also answers what-if)"]),
          ("Explanation (5)", ["get_local_explanation", "get_global_explanation", "explain_why_not",
                               "explain_how_to_be_that", "explain_how_to_still_be_this"]),
          ("Information (3)", ["get_model_information", "get_data_information",
                               "get_output_information"]),
          ("Performance (1)", ["get_model_performance"]),
          ("Opt-in (1)", ["get_llm_opinion"])]
yy = ty + th - 6.2
for g, tools in groups:
    ax.text(tx + 1.4, yy, g, ha="left", va="top", fontsize=B, fontweight="bold", color=INK)
    for i, t in enumerate(tools):
        ax.text(tx + 2.2, yy - 3.0 - i * 2.2, t, ha="left", va="top", fontsize=M, color=INK,
                family="monospace")
    yy -= 3.2 + 2.2 * len(tools) + 1.2

# methods
mx, my, mw, mh = 87.2, 14, 12.6, 38
frame(mx, my, mw, mh, C_XAI)
ax.text(mx + mw / 2, my + mh - 1.5, "Methods", ha="center", va="top", fontsize=T,
        fontweight="bold", color=INK)
meth = [("Tabular", ["SHAP,", "LIME,", "DiCE"]), ("Text", ["LIME,", "attention,", "Polyjuice"]),
        ("Image", ["Grad-CAM,", "occlusion"])]
y = my + mh - 6.0
for name, ms in meth:
    ax.text(mx + 1.0, y, name, ha="left", va="top", fontsize=B, fontweight="bold", color=INK)
    for i, m in enumerate(ms):
        ax.text(mx + 1.0, y - 3.2 - i * 2.4, m, ha="left", va="top", fontsize=B - 0.3, color=INK)
    y -= 3.2 + 2.4 * len(ms) + 1.6

# arrows
arrow(11.3, 36, 15.2, 36); label(12.9, 38.2, "ask")
arrow(15.2, 28, 11.3, 28); label(12.6, 25.6, "reply")
arrow(32.8, RY + RH / 2, 37.7, RY + RH / 2); label(35.2, RY + RH / 2 + 2.3, "call")
arrow(50.8, RY + RH / 2, 54.2, RY + RH / 2)
arrow(84.3, RY + RH / 2, 86.9, RY + RH / 2)
arrow(24, 47.2, 24, 41.3); label(24.9, 44.3, "in prompt", ha="left")
arrow(44.2, 47.2, 44.2, 41.3); label(45.1, 44.3, "validates ID", ha="left")
ax.plot([54.2, 24], [13.5, 13.5], color=INK, lw=0.8, solid_capstyle="butt")
arrow(24, 13.5, 24, 21.7)
label(39, 11.2, "tool result")

plt.savefig(OUT, facecolor="white", dpi=300)
print("saved", OUT)
