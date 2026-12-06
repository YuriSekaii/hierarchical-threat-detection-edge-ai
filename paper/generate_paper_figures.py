"""Generate publication-quality vector PDF figures for the arXiv paper.

All numbers are taken verbatim from:
- reports/MODIFICATION_REPORT_AMP_EDGE_SPEED.md
- reports/MODIFICATION_REPORT_STAGE2_FRAME_RELABEL.md
- reports/MODIFICATION_REPORT_E2E_PIPELINE_BENCHMARK.md
"""
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(PAPER_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def copy_pipeline_diagram():
    src = r"D:\Intern AI Project\realtime-ai-violence-detection\assets\inference_pipeline.png"
    dst = os.path.join(FIG_DIR, "inference_pipeline.png")
    if os.path.exists(src):
        shutil.copyfile(src, dst)
        print(f"Copied pipeline diagram -> {dst}")


def make_edge_compression_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.85), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Jetson AGX Orin MODE_50W Normal vs CUDA Graph (Stage 1 & Stage 2a)
    labels = [
        "S1 26s\nFP16",
        "S1 26s\nINT8",
        "S1 26n*\nFP16",
        "S1 26n\nQAD",
        "S2a 26s\nFP16",
        "S2a 26n*\nFP16",
        "S2a 26n\nQAD",
    ]
    normal_ms = [4.380, 5.234, 3.514, 4.335, 5.026, 3.958, 4.991]
    graph_ms = [3.132, 3.645, 2.210, 2.675, 3.488, 2.400, 2.978]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, normal_ms, w, label="Normal execute", color="#94a3b8", edgecolor="#334155", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, graph_ms, w, label="CUDA Graph", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.5)

    # Highlight promoted baselines
    for idx in (2, 5):
        b2[idx].set_facecolor("#16a34a")
        b2[idx].set_edgecolor("#14532d")

    for i, (n_v, g_v) in enumerate(zip(normal_ms, graph_ms)):
        ax1.text(x[i] + w / 2, g_v + 0.12, f"{g_v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax1.axvline(3.5, color="#cbd5e1", linestyle="--", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.8)
    ax1.set_ylabel("Pure GPU Latency (ms, B=1)")
    ax1.set_ylim(0, 6.4)
    ax1.set_title("(a) Jetson AGX Orin (50W): Launch Floor vs. Graph")
    ax1.legend(loc="upper center", ncol=2, frameon=False)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Stage 1 Pareto Frontier (AGX Orin CUDA Graph ms vs GT F1 %)
    models = [
        ("26s FP16", 3.132, 69.24, "#64748b", "o", (-18, 6)),
        ("26s INT8 PTQ", 3.645, 71.22, "#f59e0b", "s", (-46, 6)),
        ("26s Pruned30 FP16", 2.953, 78.91, "#8b5cf6", "^", (-46, 6)),
        ("26n kd26x FP16*", 2.210, 74.91, "#16a34a", "*", (8, -4)),
        ("26n Pruned25 FP16", 2.093, 69.03, "#ef4444", "v", (6, -8)),
        ("26n kd26x INT8 QAD", 2.675, 73.08, "#ea580c", "D", (6, -3)),
    ]
    for name, lat, f1, col, mk, offset in models:
        sz = 95 if mk == "*" else 42
        ax2.scatter(lat, f1, color=col, marker=mk, s=sz, zorder=4, edgecolors="black", linewidths=0.5)
        ax2.annotate(
            name, (lat, f1), xytext=offset, textcoords="offset points",
            fontsize=6.7, fontweight="bold" if "*" in name else "normal", color="#0f172a"
        )

    # Pareto curve: 26n Pruned25 -> 26n kd26x -> 26s Pruned30
    px = [2.093, 2.210, 2.953]
    py = [69.03, 74.91, 78.91]
    ax2.plot(px, py, linestyle="--", color="#16a34a", linewidth=1.0, alpha=0.75, label="FP16 Pareto front")

    ax2.set_xlabel("AGX Orin CUDA Graph Latency (ms)")
    ax2.set_ylabel("Ground-Truth Dataset F1 (%)")
    ax2.set_xlim(1.92, 3.88)
    ax2.set_ylim(67.2, 81.5)
    ax2.set_title("(b) Stage 1 Speed–Accuracy Frontier (384×640)")
    ax2.legend(loc="upper left", frameon=False)
    ax2.grid(linestyle=":", alpha=0.5)

    plt.tight_layout(pad=0.8)
    for ext in ("pdf", "png"):
        out = os.path.join(FIG_DIR, f"fig_edge_compression.{ext}")
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_edge_compression.{pdf,png}")


def make_stage2_e2e_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Stage 2 Progression on test14 & test31 (Window AUC and normal_q99 F1)
    stages = ["Shipped\nCascade", "sim3\n(Synth)", "Segments\nClips", "Segments\nAll", "relabel_v1\n(TRT FP16)"]
    auc_t14 = [0.493, 0.713, 0.908, 0.855, 0.9447]
    f1_t14 = [0.011, 0.117, 0.427, 0.629, 0.8102]
    auc_t31 = [np.nan, 0.747, 0.893, 0.840, 0.9641]
    f1_t31 = [np.nan, 0.014, 0.410, 0.602, 0.7664]

    x = np.arange(len(stages))
    ax1.plot(x, auc_t14, "-o", color="#1d4ed8", linewidth=1.6, markersize=5, label="test14 Window AUC")
    ax1.plot(x[1:], auc_t31[1:], "--s", color="#0284c7", linewidth=1.3, markersize=4.5, label="test31 Window AUC")
    ax1.plot(x, f1_t14, "-^", color="#15803d", linewidth=1.6, markersize=5, label="test14 F1 (@q99)")
    ax1.plot(x[1:], f1_t31[1:], "--D", color="#65a30d", linewidth=1.3, markersize=4.5, label="test31 F1 (@q99)")

    ax1.annotate("0.964", (4, 0.9641), xytext=(5, 2), textcoords="offset points", fontsize=6.9, fontweight="bold", color="#0284c7")
    ax1.annotate("0.945", (4, 0.9447), xytext=(5, -7), textcoords="offset points", fontsize=6.9, fontweight="bold", color="#1d4ed8")
    ax1.annotate("0.810", (4, 0.8102), xytext=(5, 0), textcoords="offset points", fontsize=6.9, fontweight="bold", color="#15803d")
    ax1.annotate("0.766", (4, 0.7664), xytext=(5, -6), textcoords="offset points", fontsize=6.9, fontweight="bold", color="#65a30d")

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=6.8)
    ax1.set_xlim(-0.25, 4.75)
    ax1.set_ylabel("Score (0.0 – 1.0)")
    ax1.set_ylim(0.0, 1.07)
    ax1.set_title("(a) Stage 2b Data-Centric Progression")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.88, edgecolor="#e2e8f0", fontsize=6.7)
    ax1.grid(linestyle=":", alpha=0.5)

    # Panel B: Full Raw-Video E2E Gate Upgrade (v1 Flat 2-hit vs v2 Per-Track 3-hit)
    metrics = ["test14\nCatch (%)", "test31\nCatch (%)", "Confuser\nBlocked (%)", "Confuser\nClean (%)"]
    v1_vals = [98.6, 95.2, 72.7, 80.0]
    v2_vals = [98.6, 95.2, 100.0, 100.0]

    x2 = np.arange(len(metrics))
    w = 0.36
    ax2.bar(x2 - w / 2, v1_vals, w, label="Flat 2-hit gate (v1)", color="#f59e0b", edgecolor="#92400e", linewidth=0.5)
    ax2.bar(x2 + w / 2, v2_vals, w, label="Per-track 3-hit gate (v2)", color="#16a34a", edgecolor="#14532d", linewidth=0.5)

    for i, (a, b) in enumerate(zip(v1_vals, v2_vals)):
        ax2.text(x2[i] - w / 2 - 0.02, a + 1.5, f"{a:.1f}", ha="center", va="bottom", fontsize=6.2)
        ax2.text(x2[i] + w / 2 + 0.02, b + 1.5, f"{b:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=6.9)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 116)
    ax2.set_title("(b) Raw-Video E2E Gate Ablation (24 Takes)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.88, edgecolor="#e2e8f0", fontsize=6.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout(pad=0.8)
    for ext in ("pdf", "png"):
        out = os.path.join(FIG_DIR, f"fig_stage2_e2e.{ext}")
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_stage2_e2e.{pdf,png}")


def make_negative_ablations_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Stage 1 Paradigm Search (RTX 3090 Latency ms log-scale vs GT 715-img F1 %)
    s1_models = [
        ("YOLO26s (kept)", 12.9, 86.9, "#16a34a", "*", (-6, 8)),
        ("Greedy NMS", 12.5, 82.3, "#64748b", "o", (-4, -13)),
        ("+ DINOv2 HOI", 33.9, 84.1, "#2563eb", "s", (4, -13)),
        ("+ Depth Filter", 113.0, 86.1, "#7c3aed", "^", (7, 2)),
        ("Grounding DINO 1.5", 186.0, 30.5, "#ea580c", "D", (-44, 9)),
        ("Sa2VA-7B + SAM2", 1911.0, 35.3, "#dc2626", "X", (-68, 9)),
    ]
    for name, lat, f1, col, mk, offset in s1_models:
        sz = 95 if mk == "*" else 44
        ax1.scatter(lat, f1, color=col, marker=mk, s=sz, zorder=4, edgecolors="black", linewidths=0.5)
        ax1.annotate(
            name, (lat, f1), xytext=offset, textcoords="offset points",
            fontsize=6.7, fontweight="bold" if "kept" in name else "normal", color="#0f172a"
        )

    ax1.axvline(33.3, color="#dc2626", linestyle="--", linewidth=0.9, alpha=0.65, label="30 FPS budget (33.3 ms)")
    ax1.set_xscale("log")
    ax1.set_xlim(7, 3400)
    ax1.set_ylim(20, 99)
    ax1.set_xlabel("RTX 3090 Inference Latency (ms, log scale)")
    ax1.set_ylabel("Ground-Truth Dataset F1 (%)")
    ax1.set_title("(a) Stage 1 Paradigm Search (640×640, IoU=0.20)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.88, edgecolor="#e2e8f0", fontsize=6.7)
    ax1.grid(which="major", linestyle=":", alpha=0.5)

    # Panel B: Stage 2 What Worked vs. What Failed (Take 002 / test31 AUC)
    exp_labels = [
        "OpenSim\n8-Yaw",
        "Orig.\nLab",
        "RMD\nBug",
        "20f\nWin",
        "sim3\nSynth",
        "Coarse\nSeg.",
        "relabel\nFP16",
    ]
    aucs = [0.330, 0.413, 0.370, 0.685, 0.747, 0.893, 0.964]
    colors = ["#dc2626", "#dc2626", "#dc2626", "#f59e0b", "#f59e0b", "#2563eb", "#16a34a"]

    x = np.arange(len(exp_labels))
    bars = ax2.bar(x, aucs, width=0.58, color=colors, edgecolor="#1e293b", linewidth=0.5)
    ax2.axhline(0.50, color="#64748b", linestyle="--", linewidth=0.9, label="Chance (0.50 AUC)")
    for i, v in enumerate(aucs):
        ax2.text(x[i], v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold" if i == 6 else "normal")

    ax2.set_xticks(x)
    ax2.set_xticklabels(exp_labels, fontsize=6.6)
    ax2.set_ylabel("Take 002 (test31) AUC")
    ax2.set_ylim(0.0, 1.09)
    ax2.set_title("(b) Stage 2 Negative vs. Positive Approaches")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.88, edgecolor="#e2e8f0", fontsize=6.7)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout(pad=0.8)
    for ext in ("pdf", "png"):
        out = os.path.join(FIG_DIR, f"fig_negative_ablations.{ext}")
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_negative_ablations.{pdf,png}")


if __name__ == "__main__":
    copy_pipeline_diagram()
    make_edge_compression_figure()
    make_stage2_e2e_figure()
    make_negative_ablations_figure()
