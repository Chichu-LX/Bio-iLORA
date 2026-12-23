from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.path import Path as MplPath
import numpy as np


OUT_DIR = Path(__file__).resolve().parent
W, H = 16, 9

INK = "#263238"
MUTED = "#6D7882"
LINE = "#B9C4CC"
BLUE = "#DCEBFA"
BLUE_EDGE = "#8AB6DD"
MINT = "#DFF3EA"
MINT_EDGE = "#83C5A9"
APRICOT = "#FBE7D4"
APRICOT_EDGE = "#E6B07D"
LAV = "#ECE6FA"
LAV_EDGE = "#B6A5DD"
YELLOW = "#FFF2C8"
YELLOW_EDGE = "#E6CB69"
ROSE = "#F7E1E8"
ROSE_EDGE = "#DCA2B7"
GRAY = "#F4F6F8"
GRAY_EDGE = "#CAD3DA"


def add_box(ax, x, y, w, h, label, sub=None, fc=GRAY, ec=GRAY_EDGE, lw=1.4, r=0.08,
            fontsize=10.5, subsize=8.2, weight="semibold", z=2):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=patches.BoxStyle("Round", pad=0.018, rounding_size=r),
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * (0.58 if sub else 0.52), label,
            ha="center", va="center", fontsize=fontsize, color=INK,
            fontweight=weight, family="DejaVu Sans", zorder=z + 1)
    if sub:
        ax.text(x + w / 2, y + h * 0.27, sub,
                ha="center", va="center", fontsize=subsize, color=MUTED,
                family="DejaVu Sans", zorder=z + 1)
    return box


def arrow(ax, p1, p2, color="#7E8B95", lw=1.45, rad=0.0, z=3, style="-|>"):
    ax.annotate(
        "", xy=p2, xytext=p1,
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            shrinkA=4,
            shrinkB=4,
            mutation_scale=10,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=z,
    )


def label(ax, x, y, s, size=8.2, color=MUTED, ha="center", weight="regular"):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center",
            family="DejaVu Sans", fontweight=weight)


def molecule_icon(ax, cx, cy, scale=1.0, color="#6A9BC8"):
    pts = []
    for k in range(6):
        a = np.pi / 6 + k * np.pi / 3
        pts.append((cx + np.cos(a) * 0.22 * scale, cy + np.sin(a) * 0.22 * scale))
    ax.add_patch(patches.Polygon(pts, closed=True, fill=False, edgecolor=color, linewidth=1.3))
    for px, py in pts[::2]:
        ax.add_patch(patches.Circle((px, py), 0.035 * scale, facecolor=color, edgecolor="white", linewidth=0.5))


def protein_icon(ax, cx, cy, scale=1.0, color="#78B395"):
    xs = np.linspace(-0.24, 0.24, 7) * scale + cx
    ys = np.sin(np.linspace(0, 2.5 * np.pi, 7)) * 0.10 * scale + cy
    ax.plot(xs, ys, color=color, lw=1.4)
    for x, y in zip(xs, ys):
        ax.add_patch(patches.Circle((x, y), 0.035 * scale, facecolor="white", edgecolor=color, linewidth=1.1))


def graph_cluster(ax, left_x, right_x, cy, scale=1.0):
    left = [(left_x, cy + 0.35), (left_x + 0.15, cy + 0.05), (left_x - 0.04, cy - 0.30)]
    right = [(right_x, cy + 0.30), (right_x - 0.12, cy), (right_x + 0.06, cy - 0.32)]
    edges = [(0, 1, 0.85), (1, 0, 0.60), (1, 2, 0.78), (2, 1, 0.45), (0, 0, 0.35)]
    for i, j, a in edges:
        ax.plot([left[i][0], right[j][0]], [left[i][1], right[j][1]],
                color="#92A9B8", lw=1.0 + a, alpha=0.72, solid_capstyle="round")
    for x, y in left:
        ax.add_patch(patches.Circle((x, y), 0.08 * scale, facecolor=BLUE, edgecolor=BLUE_EDGE, linewidth=1.1))
    for x, y in right:
        ax.add_patch(patches.Circle((x, y), 0.08 * scale, facecolor=MINT, edgecolor=MINT_EDGE, linewidth=1.1))


def heatmap_icon(ax, x, y, w, h):
    vals = np.array([[0.12, 0.45, 0.20, 0.65], [0.38, 0.18, 0.72, 0.26],
                     [0.22, 0.62, 0.35, 0.12], [0.58, 0.30, 0.18, 0.50]])
    cmap = ["#F8FBFD", "#E7F0F7", "#CEE1F0", "#AFCDE6", "#8AB6DD"]
    for i in range(4):
        for j in range(4):
            c = cmap[min(4, int(vals[i, j] * 5))]
            ax.add_patch(patches.Rectangle((x + j * w / 4, y + (3 - i) * h / 4),
                                           w / 4, h / 4, facecolor=c, edgecolor="white", linewidth=0.55))
    ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor=BLUE_EDGE, linewidth=1.0))


def draw_transformer(ax, x, y, w, h):
    add_box(ax, x, y, w, h, "Transformer Fusion", "community tokens + metadata", fc=LAV, ec=LAV_EDGE, fontsize=11)
    for k in range(4):
        ax.add_patch(patches.Rectangle((x + 0.22 + k * 0.26, y + 0.20), 0.13, h - 0.40,
                                       facecolor="white", edgecolor=LAV_EDGE, linewidth=0.9))
    label(ax, x + w - 0.53, y + h - 0.22, "Q,K,V", 7.4, LAV_EDGE, weight="semibold")


def make_figure():
    fig, ax = plt.subplots(figsize=(W, H), dpi=180)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.text(0.55, 8.55, "Bio-iLORA Architecture", fontsize=18, fontweight="bold",
            color=INK, family="DejaVu Sans", ha="left", va="center")
    ax.text(0.55, 8.20, "Graph-conditioned low-rank adaptation for joint DTI and DTA",
            fontsize=9.2, color=MUTED, family="DejaVu Sans", ha="left", va="center")

    # Stage labels
    label(ax, 1.55, 7.75, "DATA", 8, "#7E8B95", weight="bold")
    label(ax, 4.20, 7.75, "ENTITY SUMMARIES", 8, "#7E8B95", weight="bold")
    label(ax, 7.95, 7.75, "PAIR GRAPH", 8, "#7E8B95", weight="bold")
    label(ax, 12.05, 7.75, "GRAPH-CONDITIONED FUSION", 8, "#7E8B95", weight="bold")

    # Left pipeline
    add_box(ax, 0.55, 6.30, 1.90, 0.82, "Raw Records", "BindingDB / PDBbind / DAVIS / KIBA", fc=GRAY, ec=GRAY_EDGE, fontsize=9.5, subsize=6.9)
    add_box(ax, 0.55, 5.00, 1.90, 0.82, "Pair Table", "source, affinity, label rule", fc=YELLOW, ec=YELLOW_EDGE, fontsize=9.5, subsize=7.0)
    label(ax, 1.50, 4.55, r"$T_{pair}$", 9.2, YELLOW_EDGE, weight="semibold")
    arrow(ax, (1.50, 6.28), (1.50, 5.84))
    label(ax, 0.32, 5.95, "label semantics", 7.2, MUTED, ha="left")

    ligand = add_box(ax, 3.05, 6.32, 2.05, 0.86, "Ligand Graph", r"$G_d=(V_d,E_d,H_d,R_d)$", fc=BLUE, ec=BLUE_EDGE, fontsize=9.6, subsize=7.2)
    protein = add_box(ax, 3.05, 5.08, 2.05, 0.86, "Protein Graph", r"$G_t=(V_t,E_t,H_t)$", fc=MINT, ec=MINT_EDGE, fontsize=9.6, subsize=7.2)
    molecule_icon(ax, 3.34, 6.74, 0.9, BLUE_EDGE)
    protein_icon(ax, 3.36, 5.50, 0.9, MINT_EDGE)
    arrow(ax, (2.45, 6.71), (3.02, 6.74))
    arrow(ax, (2.45, 5.41), (3.02, 5.50))

    add_box(ax, 3.04, 3.55, 2.08, 0.88, "Leiden Communities", "small + macro scales", fc=GRAY, ec=GRAY_EDGE, fontsize=9.6, subsize=7.2)
    for x0, c, ec in [(3.42, BLUE, BLUE_EDGE), (4.36, MINT, MINT_EDGE)]:
        for dx, dy, rr in [(0, 0.12, 0.07), (0.17, -0.02, 0.05), (-0.16, -0.08, 0.055)]:
            ax.add_patch(patches.Circle((x0 + dx, 3.84 + dy), rr, facecolor=c, edgecolor=ec, linewidth=1.0))
    arrow(ax, (4.08, 6.30), (4.08, 4.46))
    arrow(ax, (4.08, 5.06), (4.08, 4.46))
    label(ax, 5.02, 4.84, r"$S_d,\ S_t$", 8.5, MUTED)

    # Central pair graph
    add_box(ax, 6.15, 4.95, 3.20, 1.62, "Cross-Community Graph", r"$\kappa_{ab}=\sum_m\theta_m\kappa_m(a,b)$  |  TopK edges", fc=APRICOT, ec=APRICOT_EDGE, fontsize=10.6, subsize=7.5)
    graph_cluster(ax, 6.82, 8.65, 5.70, 1.0)
    label(ax, 6.82, 5.05, "ligand communities", 7.1, BLUE_EDGE)
    label(ax, 8.65, 5.05, "protein communities", 7.1, MINT_EDGE)
    arrow(ax, (5.13, 4.00), (6.13, 5.55), rad=-0.10)
    label(ax, 7.75, 4.52, r"$G^{\times}_{dt}$", 11, APRICOT_EDGE, weight="bold")

    add_box(ax, 6.20, 2.78, 1.42, 0.86, "Tokens", r"$X_i$", fc=BLUE, ec=BLUE_EDGE, fontsize=9.2, subsize=8.5)
    add_box(ax, 7.93, 2.78, 1.42, 0.86, "Graph Bias", r"$B_{pq}=\mathrm{norm}(\kappa_{pq})$", fc=MINT, ec=MINT_EDGE, fontsize=9.2, subsize=6.6)
    heatmap_icon(ax, 8.22, 2.93, 0.55, 0.38)
    arrow(ax, (7.18, 4.95), (6.92, 3.66), rad=0.08)
    arrow(ax, (8.25, 4.95), (8.62, 3.66), rad=-0.08)
    label(ax, 7.77, 2.42, r"$Z_i=(X_i,B_i,e_i,m_i)$", 8.5, MUTED, weight="semibold")

    # Fusion branches
    draw_transformer(ax, 10.35, 5.72, 2.78, 1.05)
    add_box(ax, 10.28, 4.42, 2.92, 0.82, "Graph-Biased Attention", r"$\mathrm{softmax}(QK^\top/\sqrt{d_h}+\tilde B)$", fc=LAV, ec=LAV_EDGE, fontsize=9.4, subsize=6.9)
    add_box(ax, 10.28, 3.24, 2.92, 0.82, "Latent Interaction Graph", r"$\tilde B=\bar B+B^{lat}$  |  Poisson + Laplace", fc=ROSE, ec=ROSE_EDGE, fontsize=9.3, subsize=6.8)
    arrow(ax, (9.35, 3.20), (10.25, 4.82), rad=-0.08)
    arrow(ax, (9.35, 3.20), (10.25, 3.65), rad=0.04)
    arrow(ax, (11.74, 4.40), (11.74, 5.70))
    arrow(ax, (11.74, 4.06), (11.74, 4.40))

    add_box(ax, 10.55, 1.78, 2.42, 0.82, "Graph Condition", r"$h^{graph}=f_{cond}([\mathrm{Pool}(H),\mathrm{Stats}(\tilde B)])$", fc=YELLOW, ec=YELLOW_EDGE, fontsize=9.4, subsize=6.25)
    arrow(ax, (8.64, 2.78), (10.52, 2.22), rad=0.04)
    arrow(ax, (11.00, 3.24), (11.58, 2.62), rad=0.10)

    add_box(ax, 13.78, 3.88, 1.72, 1.38, "Routed LoRA", r"$\pi=\mathrm{softmax}(W_\pi h)$" + "\n" + r"$\Delta W_i=\frac{\alpha}{r}\sum_e\pi_eB_eA_e$", fc=APRICOT, ec=APRICOT_EDGE, fontsize=9.4, subsize=6.2)
    for k, c in enumerate([BLUE_EDGE, MINT_EDGE, APRICOT_EDGE, LAV_EDGE]):
        ax.add_patch(patches.Circle((14.18 + 0.28 * k, 4.88), 0.065, facecolor="white", edgecolor=c, linewidth=1.1))
    label(ax, 14.64, 4.55, "Q,V adapters", 7.2, MUTED)
    arrow(ax, (12.98, 2.22), (13.76, 4.35), rad=-0.12)
    arrow(ax, (13.13, 6.26), (13.76, 4.95), rad=-0.08)

    add_box(ax, 13.68, 6.25, 1.84, 0.70, "Pair Representation", r"$z_i=\mathrm{LN}(h^{L}_{cls})$", fc=GRAY, ec=GRAY_EDGE, fontsize=8.8, subsize=6.8)
    arrow(ax, (14.64, 5.28), (14.64, 6.23))
    arrow(ax, (13.13, 6.26), (13.66, 6.58))

    add_box(ax, 13.68, 7.34, 0.82, 0.58, "DTI", r"$\hat p_i$", fc=BLUE, ec=BLUE_EDGE, fontsize=9.6, subsize=7.6)
    add_box(ax, 14.70, 7.34, 0.82, 0.58, "DTA", r"$\hat y_i$", fc=MINT, ec=MINT_EDGE, fontsize=9.6, subsize=7.6)
    arrow(ax, (14.24, 6.96), (14.10, 7.32), rad=0.08)
    arrow(ax, (14.96, 6.96), (15.10, 7.32), rad=-0.08)

    add_box(ax, 0.58, 1.12, 3.35, 0.80, "Training Objective", "L = cls + reg + graph regularizers", fc=GRAY, ec=GRAY_EDGE, fontsize=9.6, subsize=7.4)
    add_box(ax, 4.35, 1.12, 4.55, 0.80, "Interpretable Diagnostics", "cross edges  |  edge rates  |  sparsity  |  routing entropy", fc=GRAY, ec=GRAY_EDGE, fontsize=9.6, subsize=7.1)
    arrow(ax, (13.72, 4.18), (8.92, 1.55), rad=-0.18, color="#9AA7B0", lw=1.1, style="->")
    arrow(ax, (11.50, 3.24), (8.70, 1.92), rad=-0.08, color="#9AA7B0", lw=1.1, style="->")

    # Two-use callout
    ax.add_patch(patches.FancyBboxPatch((9.85, 7.16), 5.68, 0.46,
                                        boxstyle=patches.BoxStyle("Round", pad=0.018, rounding_size=0.07),
                                        facecolor="white", edgecolor=APRICOT_EDGE, linewidth=1.0))
    label(ax, 12.70, 7.39, "The pair graph enters twice: attention prior + LoRA condition",
          8.2, APRICOT_EDGE, weight="bold")

    # Subtle equation strip for input flow
    ax.text(0.58, 0.45,
            r"$D_{raw}\rightarrow T_{pair}\rightarrow(G_d,G_t)\rightarrow(S_d,S_t)\rightarrow G^{\times}_{dt}\rightarrow(X,B,e)\rightarrow h^{graph}\rightarrow z\rightarrow(\hat p,\hat y)$",
            fontsize=10.2, color="#53626E", family="DejaVu Sans", ha="left", va="center")

    plt.tight_layout(pad=0.15)
    return fig


if __name__ == "__main__":
    fig = make_figure()
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(OUT_DIR / f"bio_ilora_architecture.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
