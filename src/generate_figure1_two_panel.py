from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np
import networkx as nx

# Register Times New Roman
for _font_path in (
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/timesi.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/timesbi.ttf",
):
    if Path(_font_path).exists():
        font_manager.fontManager.addfont(_font_path)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 180,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

colors = {
    0: "#9ecae1", 1: "#b2df8a", 2: "#fdbf6f", 3: "#f7b6d2",
}
DARK = "#555555"
GRAY = "#bbbbbb"

# Two-panel figure
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10, 3.5))

# ===========================================================================
# Left Panel: Sequence + Metrics
# ===========================================================================
ax_left.axis("off")
ax_left.set_xlim(0, 10)
ax_left.set_ylim(0, 10)

seq = [0, 1, 2, 1, 0, 3, 2, 0, 1]

# plotting parameters
box_w, box_h = 0.75, 0.75       #
dx = 0.88                       # 
x0 = 0.95                       #
y_box_center = 9.0              #
y_box_bottom = y_box_center - box_h / 2

#label ct =
ax_left.text(x0 - 0.25, y_box_center, r"$c_t=$", fontsize=18, ha="right", va="center")

# Draw boxes and labels
for i, c in enumerate(seq):
    xi = x0 + i * dx
    box = FancyBboxPatch(
        (xi, y_box_bottom), box_w, box_h,
        boxstyle="round,pad=0.04",
        facecolor=colors[c],
        edgecolor=DARK,
        linewidth=1
    )
    ax_left.add_patch(box)
    ax_left.text(xi + box_w / 2, y_box_center, str(c), ha="center", va="center", fontsize=18)


for i in range(len(seq)):
    x = x0 + i * dx + box_w / 2
    ax_left.plot([x, x], [8.2, 8.45], 'k-', lw=0.8)
    ax_left.text(x, 7.9, f"$t={i}$", ha="center", va="top", fontsize=14)

# formulation
ax_left.text(x0 + (len(seq) - 1) * dx / 2 + box_w / 2, 6.9, r"$\chi(s_t)=c_t$", fontsize=14, ha="center")

# Channel occupancy (left bottom)
ax_occ = fig.add_axes([0.08, 0.15, 0.15, 0.25])
occ = [0.25, 0.25, 0.25, 0.25]
ax_occ.bar(range(4), occ, color=[colors[i] for i in range(4)], edgecolor=DARK, linewidth=0.8)
ax_occ.set_ylim(0, 1)
ax_occ.set_xlabel("channel $f$", fontsize=14)
ax_occ.set_ylabel("$p_f$", fontsize=14)
ax_occ.set_title("Channel occupancy $p_f$", fontsize=14)
ax_occ.tick_params(labelsize=10)

# Hamming correlation (right bottom)
ax_ham = fig.add_axes([0.28, 0.15, 0.15, 0.25])
tau = np.arange(-4, 5)
H = np.zeros_like(tau, dtype=float)
H[4] = 1
ax_ham.plot(tau, H, "-o", color="#2563eb", markerfacecolor="white", lw=1.2, markersize=4)
ax_ham.axvline(0, linestyle="--", color="gray", linewidth=0.8)
ax_ham.set_ylim(-0.1, 1.1)
ax_ham.set_xlabel(r"lag $\tau$", fontsize=14)
ax_ham.set_title("Hamming correlation\n$H(\\tau), H_{\\max}$", fontsize=14)
ax_ham.tick_params(labelsize=10)

# ===========================================================================
# Right Panel: State Graph
# ===========================================================================
ax_right.axis("off")
ax_right.set_xlim(-1.2, 1.2)
ax_right.set_ylim(-1.75, 1.3)

# Build graph: 13 nodes, cycle 0-10, omitted 11,12
G = nx.DiGraph()
nodes = list(range(13))
G.add_nodes_from(nodes)

cycle = list(range(11))
for i in range(len(cycle)):
    G.add_edge(cycle[i], cycle[(i+1) % len(cycle)])

# Extra edges
extra = [
    (0, 11), (1, 11), (2, 12), (3, 12), (4, 11),
    (5, 12), (6, 12), (7, 11), (8, 12), (9, 11), (10, 12),
    (11, 12), (12, 11)
]
G.add_edges_from(extra)

# Hand-tuned positions
pos = {
    0: (0, 1), 1: (0.6, 0.85), 2: (0.95, 0.35),
    3: (0.9, -0.25), 4: (0.55, -0.8), 5: (0, -1),
    6: (-0.55, -0.8), 7: (-0.9, -0.25), 8: (-0.95, 0.35),
    9: (-0.6, 0.85), 10: (-0.2, 1.1),
    11: (0, 0.45), 12: (0, -0.15),
}

# Draw all edges (gray background)
for u, v in G.edges():
    x0_e, y0_e = pos[u]
    x1_e, y1_e = pos[v]
    ax_right.annotate("", xy=(x1_e, y1_e), xytext=(x0_e, y0_e),
                      arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8, alpha=0.4))

# Draw cycle edges (blue thick)
for i in range(len(cycle)):
    u, v = cycle[i], cycle[(i+1) % len(cycle)]
    x0_e, y0_e = pos[u]
    x1_e, y1_e = pos[v]
    ax_right.annotate("", xy=(x1_e, y1_e), xytext=(x0_e, y0_e),
                      arrowprops=dict(arrowstyle="->", color="#2563eb", lw=2.5))

# Draw nodes
for n in nodes:
    x, y = pos[n]
    if n in [11, 12]:  # Omitted
        ax_right.scatter(x, y, s=300, color=GRAY, edgecolors=DARK, linewidths=1.5, zorder=3)
    else:              # Cycle nodes
        ax_right.scatter(x, y, s=300, color=colors[n % 4], edgecolors=DARK, linewidths=1.5, zorder=3)
    ax_right.text(x, y, str(n), ha="center", va="center", fontsize=14, weight="bold", zorder=4)

# Formulas
ax_right.text(0, -1.28, r"$s_t=(c_{t-1},c_t,\tau_t)$", ha="center", va="center", fontsize=14)
ax_right.text(0, -1.68, r"$\rho(C)=\dfrac{|V(C)|}{|V(D)|}$", ha="center", va="center", fontsize=14)

plt.tight_layout()

output_dir = Path("hcph_acda_overleaf/figures")
output_dir.mkdir(parents=True, exist_ok=True)
for suffix in ("pdf", "png", "svg"):
    fig.savefig(output_dir / f"fig1_sequence_vs_state.{suffix}", bbox_inches="tight", dpi=300)
    print(f"✓ Generated: {output_dir / f'fig1_sequence_vs_state.{suffix}'}")
plt.close(fig)