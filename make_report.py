"""
Build all deliverable outputs from results/metrics.json:

  results/summary.csv               headline metrics per run
  results/figures/banner.png        README hero
  results/figures/mechanism.png     the one-step pipeline
  results/figures/formula.png       the four equations, rendered
  results/figures/fig_forgetting.png  task-A accuracy while training on task B
  results/figures/fig_retention.png   what survives, per mode

Also prints the summary as a markdown table and verifies that snapshot
FwLR's task-A trajectory was bit-identical to SGD's (same-seed property).
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PKG_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

ORDER = ["sgd", "adam", "fwlr_snap_k10", "fwlr_snap_k30", "fwlr_live_k10",
         "fwlr_live_abs_k10_s1", "fwlr_live_abs_fade_k10_s1",
         "fwlr_adam_snap_k10", "fwlr_adam_live_abs_k10_s1"]
LABELS = {
    "sgd": "SGD + momentum",
    "adam": "Adam",
    "fwlr_snap_k10": "snapshot κ=10",
    "fwlr_snap_k30": "snapshot κ=30",
    "fwlr_live_k10": "live κ=10 (melts)",
    "fwlr_live_abs_k10_s1": "live + absolute κ=10",
    "fwlr_live_abs_fade_k10_s1": "live + absolute, fade λ=0.99986",
    "fwlr_adam_snap_k10": "Adam + snapshot κ=10",
    "fwlr_adam_live_abs_k10_s1": "Adam + live-abs κ=10",
}
COLORS = {
    "sgd": "#E74C3C", "adam": "#95A5A6",
    "fwlr_snap_k10": "#2E86DE", "fwlr_snap_k30": "#2E86DE",
    "fwlr_live_k10": "#F39C12", "fwlr_live_abs_k10_s1": "#27AE60",
    "fwlr_live_abs_fade_k10_s1": "#16A085",
    "fwlr_adam_snap_k10": "#8E44AD", "fwlr_adam_live_abs_k10_s1": "#8E44AD",
}
DARK, INK, SUB = "#0B1B2B", "#FFFFFF", "#B9C6D2"


def load():
    with open(os.path.join(RESULTS_DIR, "metrics.json")) as f:
        return json.load(f)


def curves(metrics, run, phase):
    return metrics[run][phase]["curves"]


# ------------------------------------------------------------------ #
# summary                                                             #
# ------------------------------------------------------------------ #
def write_summary(metrics):
    rows = []
    for run in ORDER:
        entry = metrics[run]
        e = entry["evals"]
        rows.append({
            "run": run,
            "A_after_A": round(e["A_after_A"], 4),
            "A_after_B": round(e["A_after_B"], 4),
            "retention_A": round(e["A_after_B"] / max(e["A_after_A"], 1e-9), 3),
            "forgetting_drop": round(e["A_after_A"] - e["A_after_B"], 4),
            "B_after_B": round(e["B_after_B"], 4),
            "ms_per_step_A": entry["speed_summary"]["ms_per_step_A"],
            "ms_per_step_B": entry["speed_summary"]["ms_per_step_B"],
            "steps_to_95_A": entry["speed_summary"]["steps_to_95_A"],
            "train_wall_total_s": entry["speed_summary"]["train_wall_total_s"],
        })

    path = os.path.join(RESULTS_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n| run | A after A | A after B | retention | B after B | "
          "ms/step A | ms/step B |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {LABELS[r['run']]} | {r['A_after_A']:.4f} | "
              f"{r['A_after_B']:.4f} | {r['retention_A']:.3f} | "
              f"{r['B_after_B']:.4f} | {r['ms_per_step_A']:.2f} | "
              f"{r['ms_per_step_B']:.2f} |")
    print(f"\nsummary.csv written to {path}")
    return rows


def verify_identical_taskA(metrics):
    """Snapshot FwLR and SGD must have exactly the same task-A trajectory."""
    a = np.array(curves(metrics, "sgd", "phase_A"))
    b = np.array(curves(metrics, "fwlr_snap_k10", "phase_A"))
    diff = float(np.abs(a - b).max())
    assert diff == 0.0, f"task-A trajectories differ by {diff}"
    print(f"task-A trajectory check: snapshot FwLR == SGD bit-identical "
          f"(max diff {diff})")


# ------------------------------------------------------------------ #
# banner                                                              #
# ------------------------------------------------------------------ #
def fig_banner(metrics):
    fig = plt.figure(figsize=(10.5, 3.0), dpi=150)
    fig.patch.set_facecolor(DARK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(DARK)
    ax.axis("off")
    ax.text(0.045, 0.60, "FwLR", fontsize=42, fontweight="bold",
            color=INK, va="center", family="DejaVu Sans")
    ax.text(0.045, 0.37, "Firing-weighted Learning Rate", fontsize=15,
            color="#8FB8DC", va="center")
    ax.text(0.045, 0.18, "every weight sets its own learning rate "
            "from how much it has fired", fontsize=10, color=SUB,
            va="center")
    # mini forgetting curves, right side
    inset = fig.add_axes([0.56, 0.16, 0.38, 0.70])
    inset.patch.set_alpha(0.0)
    offset = max(c[0] for c in curves(metrics, "sgd", "phase_A"))
    for run, col, lw in [("sgd", "#FF6B6B", 1.8),
                         ("fwlr_live_abs_k10_s1", "#58D68D", 1.8),
                         ("fwlr_snap_k30", "#5DADE2", 2.2)]:
        A = np.array(curves(metrics, run, "phase_A"))
        B = np.array(curves(metrics, run, "phase_B"))
        x = np.concatenate([A[:, 0], offset + B[:, 0]])
        y = np.concatenate([A[:, 2], B[:, 2]])
        inset.plot(x, y, color=col, lw=lw, solid_capstyle="round")
    inset.axvspan(offset, offset + 1404, color="white", alpha=0.07)
    inset.text(offset + 700, 0.30, "task B", color=SUB, fontsize=8,
               ha="center")
    inset.set_xticks([]), inset.set_yticks([])
    for s in inset.spines.values():
        s.set_visible(False)
    inset.set_title("MNIST accuracy through both tasks", color=SUB,
                    fontsize=8.5, pad=4)
    inset.set_ylim(0.15, 1.0)
    fig.savefig(os.path.join(FIG_DIR, "banner.png"), facecolor=DARK)
    plt.close(fig)


# ------------------------------------------------------------------ #
# mechanism pipeline                                                  #
# ------------------------------------------------------------------ #
def fig_mechanism():
    fig, ax = plt.subplots(figsize=(13, 3.6), dpi=150, constrained_layout=True)
    ax.set_xlim(0, 13.6), ax.set_ylim(0, 3.8)
    ax.axis("off")
    boxes = [
        ("backprop", "$g_i$", "#7F8C8D"),
        ("firing momentum", "$m \\leftarrow \\beta m + (1\\!-\\!\\beta)|g|$",
         "#F39C12"),
        ("importance bank", "$I \\leftarrow \\lambda I + m$", "#16A085"),
        ("normalize", "$\\hat{I} = I/\\overline{I}$  or  $\\min(I/s,\\,10)$",
         "#2E86DE"),
        ("protect", "$p = 1/(1+\\kappa\\,\\hat{I})$", "#27AE60"),
        ("step size", "$\\eta\\, p \\;\\to\\;$ SGD / Adam", "#8E44AD"),
    ]
    w, h, yc = 1.85, 1.5, 2.05
    centers = [1.15 + i * 2.24 for i in range(len(boxes))]
    for (title, body, col), cx in zip(boxes, centers):
        ax.add_patch(plt.Rectangle((cx - w / 2, yc - h / 2), w, h,
                                   facecolor="white", edgecolor=col,
                                   linewidth=2.2, zorder=2,
                                   joinstyle="round"))
        ax.text(cx, yc + 0.38, title, ha="center", va="center", fontsize=10,
                fontweight="bold", color=col, zorder=3)
        ax.text(cx, yc - 0.22, body, ha="center", va="center", fontsize=9.5,
                color="#2C3E50", zorder=3)
    for c0, c1 in zip(centers[:-1], centers[1:]):
        ax.annotate("", xy=(c1 - w / 2 - 0.06, yc), xytext=(c0 + w / 2 + 0.06, yc),
                    arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.8))
    ax.text((centers[0] + centers[-1]) / 2, 0.45,
            "backpropagation is untouched — only each weight's step size changes",
            fontsize=10.5, color="#2C3E50", ha="center", style="italic")
    fig.savefig(os.path.join(FIG_DIR, "mechanism.png"))
    plt.close(fig)


# ------------------------------------------------------------------ #
# formula                                                             #
# ------------------------------------------------------------------ #
def fig_formula():
    fig = plt.figure(figsize=(9.2, 6.4), dpi=150)
    fig.text(0.5, 0.955, "FwLR — Firing-weighted Learning Rate",
             ha="center", va="top", fontsize=17, fontweight="bold")
    eqs = [
        (r"$m_i^{(t)} \;=\; \beta\, m_i^{(t-1)} \;+\; (1-\beta)\,|g_i^{(t)}|$",
         "firing momentum  m  — the new per-weight parameter: EMA of how hard weight i fires "
         "(g from ordinary backprop)"),
        (r"$I_i^{(t)} \;=\; \lambda\, I_i^{(t-1)} \;+\; m_i^{(t)}$",
         "importance memory  I  — the momentum is banked (λ=1: monotone, never fades; "
         "λ<1: stale importance fades)"),
        (r"$\hat{I}_i \;=\; \min\!\left(\dfrac{I_i}{\overline{I}_{\,\ell(i)} \,+\, \varepsilon},\; 10\right),"
         r"\qquad p_i \;=\; \dfrac{1}{1+\kappa\,\hat{I}_i},\qquad \eta_i \;=\; \eta\, p_i$",
         "protection factor  p  — relative firing history sets each weight's own learning rate "
         "(live+absolute: Î = min(I/s, 10), no layer mean)"),
        (r"$v_i^{(t)} \;=\; \mu\, v_i^{(t-1)} \;+\; p_i\, g_i^{(t)},\qquad "
         r"w_i^{(t)} \;=\; w_i^{(t-1)} \;-\; \eta\, v_i^{(t)}$",
         "update — plain backprop + SGD momentum (or Adam: p scales the step Adam produces); "
         "only the step size changed"),
    ]
    y = 0.835
    for eq, note in eqs:
        fig.text(0.5, y, eq, ha="center", va="top", fontsize=15)
        fig.text(0.5, y - 0.085, note, ha="center", va="top", fontsize=9.5,
                 color="#444444", wrap=True)
        y -= 0.205
    fig.text(0.5, 0.03, r"$\beta$=0.99 (firing-EMA decay)   ·   $\kappa$=protection strength "
             r"   ·   $\overline{I}_{\ell(i)}$=mean importance of weight $i$'s layer"
             r"   ·   $s$=absolute scale   ·   $\lambda$=bank decay",
             ha="center", fontsize=9.5, color="#555555")
    fig.savefig(os.path.join(FIG_DIR, "formula.png"))
    plt.close(fig)


# ------------------------------------------------------------------ #
# forgetting curves                                                   #
# ------------------------------------------------------------------ #
def fig_forgetting(metrics):
    fig, ax = plt.subplots(figsize=(9.6, 5.6), dpi=150, constrained_layout=True)
    lines = [
        ("sgd", 2.4, "-"), ("adam", 2.0, "-"),
        ("fwlr_live_k10", 1.6, ":"), ("fwlr_snap_k30", 2.8, "-"),
        ("fwlr_live_abs_k10_s1", 2.6, "-"),
        ("fwlr_live_abs_fade_k10_s1", 2.0, "--"),
    ]
    for run, lw, ls in lines:
        c = np.array(curves(metrics, run, "phase_B"))
        ax.plot(c[:, 0], c[:, 2], lw=lw, ls=ls, color=COLORS[run],
                label=LABELS[run], solid_capstyle="round")
    ax.axhline(metrics["sgd"]["evals"]["A_after_A"], color="#B03A2E",
               ls="--", lw=1, alpha=0.5)
    ax.text(1390, metrics["sgd"]["evals"]["A_after_A"] + 0.015,
            "start of task B", fontsize=8.5, color="#B03A2E", ha="right")
    ax.set_xlabel("training step within task B (FashionMNIST)")
    ax.set_ylabel("accuracy on task A (MNIST)")
    ax.set_title("Catastrophic forgetting: task-A accuracy while training on task B")
    ax.legend(fontsize=9, loc="center right", framealpha=0.9)
    ax.set_ylim(0.2, 1.0)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(FIG_DIR, "fig_forgetting.png"))
    plt.close(fig)


# ------------------------------------------------------------------ #
# retention bars                                                      #
# ------------------------------------------------------------------ #
def fig_retention(metrics):
    runs = sorted(ORDER, key=lambda r: metrics[r]["evals"]["A_after_B"]
                  / max(metrics[r]["evals"]["A_after_A"], 1e-9))
    vals = [metrics[r]["evals"]["A_after_B"] / max(metrics[r]["evals"]["A_after_A"], 1e-9)
            for r in runs]
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=150, constrained_layout=True)
    bars = ax.barh([LABELS[r] for r in runs], vals,
                   color=[COLORS[r] for r in runs], height=0.62)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v*100:.1f}%",
                va="center", fontsize=9.5, color="#2C3E50")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("retention = task-A accuracy after task B, relative to after task A")
    ax.set_title("What survives of task A (higher = less forgetting)")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    fig.savefig(os.path.join(FIG_DIR, "fig_retention.png"))
    plt.close(fig)


def check_figures():
    names = ["banner.png", "mechanism.png", "formula.png",
             "fig_forgetting.png", "fig_retention.png"]
    for name in names:
        path = os.path.join(FIG_DIR, name)
        im = Image.open(path).convert("L")
        h = im.histogram()
        ratio = 1 - h[255] / sum(h)
        assert os.path.getsize(path) > 10_000 and ratio > 0.02, \
            f"{name} looks blank (non-white ratio {ratio:.4f})"
        print(f"  {name}: {im.size}, non-white ratio {ratio:.3f}  OK")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    m = load()
    write_summary(m)
    verify_identical_taskA(m)
    fig_banner(m)
    fig_mechanism()
    fig_formula()
    fig_forgetting(m)
    fig_retention(m)
    check_figures()
    print("all figures written")
