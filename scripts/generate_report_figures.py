"""Generate 300-DPI publication figures for the CO4029 LaTeX report from real CSV benchmarks."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "report" / "image"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def make_fig1_lfw_tradeoff() -> None:
    rows = list(csv.DictReader((ROOT / "benchmark_result" / "lfw_benchmark_summary.csv").open(encoding="utf-8")))
    names = [r["Pipeline"].replace(" + ", "\n+ ") for r in rows]
    lat = np.array([float(r["Latency (ms)"]) for r in rows])
    eer = np.array([float(r["EER (%)"]) for r in rows])
    tar = np.array([float(r["TAR @ FPR<=0.01% (%)"]) for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: Latency vs TAR @ FAR <= 0.01%
    colors = ["#94a3b8" if "scrfd_500m + mobilefacenet" not in r["Pipeline"] else "#1d5eff" for r in rows]
    sizes = [160 if "scrfd_500m + mobilefacenet" in r["Pipeline"] else 85 for r in rows]
    ax1.scatter(lat, tar, c=colors, s=sizes, edgecolors="#0f172a", linewidths=1.0, zorder=4)
    ax1.axvline(300.0, color="#dc2626", linestyle="--", linewidth=1.3, label="NFR Latency Budget (300 ms)")

    offsets = [
        (10, -10),   # yunet + mbf (46, 93.87)
        (-18, -36),  # scrfd_500m + mbf (82.7, 98.13) -> cleanly below point
        (-12, 16),   # scrfd_500m + ir18 (160.2, 98.33) -> cleanly above point
        (-112, -4),  # scrfd_500m + ir50 (294.1, 99.47) -> cleanly to the left
        (8, -22),    # scrfd_2.5g + ir18 (261.6, 98.47) -> cleanly below-right
        (-102, -24), # scrfd_2.5g + ir50 (393.9, 99.53) -> cleanly below-left
    ]
    short_labels = [
        "YuNet + MBF",
        "SCRFD-500M + MBF\n(Selected: 16.1 MB)",
        "SCRFD-500M + IR18",
        "SCRFD-500M + IR50\n(176.9 MB)",
        "SCRFD-2.5G + IR18",
        "SCRFD-2.5G + IR50",
    ]
    for i, txt in enumerate(short_labels):
        weight = "bold" if i == 1 else "normal"
        col = "#1d5eff" if i == 1 else "#1e293b"
        ax1.annotate(
            txt,
            (lat[i], tar[i]),
            xytext=offsets[i],
            textcoords="offset points",
            fontsize=8.2,
            fontweight=weight,
            color=col,
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
        )
    ax1.set_title("(a) CPU Latency vs. TAR @ FAR ≤ 0.01% (LFW)")
    ax1.set_xlabel("CPU Inference Latency (ms / face)")
    ax1.set_ylabel("TAR @ FAR ≤ 0.01% (%)")
    ax1.set_xlim(20, 430)
    ax1.set_ylim(93.0, 100.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: EER comparison bar chart
    y_pos = np.arange(len(rows))
    bar_colors = ["#1d5eff" if i == 1 else ("#ef4444" if eer[i] > 1.5 else "#64748b") for i in range(len(rows))]
    bars = ax2.barh(y_pos, eer, color=bar_colors, edgecolor="#0f172a", linewidth=0.6)
    ax2.axvline(1.5, color="#dc2626", linestyle="--", linewidth=1.3, label="NFR Ceiling (EER < 1.5%)")
    for b, val in zip(bars, eer):
        ax2.text(val + 0.08, b.get_y() + b.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r["Pipeline"] for r in rows], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_title("(b) Equal Error Rate (EER) Across 6 Pipelines")
    ax2.set_xlabel("Equal Error Rate (%) — Lower is Better")
    ax2.set_xlim(0, 4.6)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_lfw_tradeoff.png", dpi=300)
    plt.close(fig)


def make_fig2_db_latency() -> None:
    rows = list(csv.DictReader((ROOT / "benchmark_result" / "db_benchmark_raw.csv").open(encoding="utf-8")))
    sub = [r for r in rows if int(r["scale_users"]) == 5000]
    concs = [1, 10, 50]

    def get_vals(arch: str, metric: str) -> list[float]:
        return [
            float(next(r[metric] for r in sub if r["arch"] == arch and int(r["concurrency"]) == c))
            for c in concs
        ]

    sync_p50 = get_vals("A2_pg16_sync_log", "p50_ms")
    sync_p99 = get_vals("A2_pg16_sync_log", "p99_ms")
    async_p50 = get_vals("A2_pg16_async_log", "p50_ms")
    async_p99 = get_vals("A2_pg16_async_log", "p99_ms")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=False)
    x = np.arange(len(concs))
    w = 0.34

    # Panel A: 1 and 10 threads (operational NFR zoom)
    x_op = np.arange(2)
    b1 = ax1.bar(x_op - w / 2, sync_p99[:2], w, label="Sync Log (p99)", color="#f59e0b", edgecolor="#0f172a", lw=0.6)
    b2 = ax1.bar(x_op + w / 2, async_p99[:2], w, label="Async Log (p99)", color="#1d5eff", edgecolor="#0f172a", lw=0.6)
    ax1.axhline(20.0, color="#dc2626", linestyle="--", linewidth=1.5, label="NFR Ceiling (p99 ≤ 20 ms)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x_op)
    ax1.set_xticklabels(["1 Thread\n(Single Door)", "10 Threads\n(10 Concurrent Doors)"])
    ax1.set_ylabel("p99 Latency (ms)")
    ax1.set_ylim(0, 24)
    ax1.set_title("(a) Operational Concurrency (5,000 Users, K=3, AES-GCM)")
    ax1.legend(loc="upper left", fontsize=8.3)

    # Panel B: Full scale 1, 10, 50 threads (p50 vs p99)
    w2 = 0.2
    ax2.bar(x - 1.5 * w2, sync_p50, w2, label="Sync p50", color="#fde68a", edgecolor="#0f172a", lw=0.5)
    ax2.bar(x - 0.5 * w2, sync_p99, w2, label="Sync p99", color="#f59e0b", edgecolor="#0f172a", lw=0.5)
    ax2.bar(x + 0.5 * w2, async_p50, w2, label="Async p50", color="#93c5fd", edgecolor="#0f172a", lw=0.5)
    ax2.bar(x + 1.5 * w2, async_p99, w2, label="Async p99", color="#1d5eff", edgecolor="#0f172a", lw=0.5)
    ax2.axhline(20.0, color="#dc2626", linestyle="--", linewidth=1.3, label="20 ms NFR")
    for idx in range(len(concs)):
        ax2.text(x[idx] + 1.5 * w2, async_p99[idx] + 1.8, f"{async_p99[idx]:.1f}", ha="center", fontsize=7.8, color="#1d5eff", fontweight="bold")
        ax2.text(x[idx] - 0.5 * w2, sync_p99[idx] + 1.8, f"{sync_p99[idx]:.1f}", ha="center", fontsize=7.8, color="#b45309")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["1 Thread", "10 Threads", "50 Threads\n(Stress: 0% Lock Err)"])
    ax2.set_ylabel("Latency (ms)")
    ax2.set_ylim(0, 102)
    ax2.set_title("(b) p50 & p99 Scaling up to 50-Thread Stress Test")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_db_latency.png", dpi=300)
    plt.close(fig)


def make_fig3_quant_enc() -> None:
    labels = ["V1\n(fp32)", "V2\n(fp16)", "V3\n(int8)", "V4\n(fp32+AES)"]
    bytes_vec = [2048, 1024, 520, 2076]
    max_err = [0.0, 0.000038, 0.001118, 0.0]
    dec_p99 = [0.0052, 0.0625, 0.0230, 0.0214]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    x = np.arange(len(labels))
    cols = ["#64748b", "#0ea5e9", "#ef4444", "#14804a"]

    # Panel A: Max Cosine Error |ds|_max
    bars1 = ax1.bar(x, [e * 1000 for e in max_err], color=cols, edgecolor="#0f172a", lw=0.6, width=0.55)
    ax1.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Hard Constraint (|Δs| < 1.0 × 10⁻³)")
    for b, val in zip(bars1, max_err):
        txt = "0.000" if val == 0 else f"{val*1000:.3f}"
        ax1.text(b.get_x() + b.get_width() / 2, val * 1000 + 0.04, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Max Cosine Error |Δs|_max (× 10⁻³)")
    ax1.set_ylim(0, 1.38)
    ax1.set_title("(a) Maximum Cosine Error Across Vector Formats")
    ax1.legend(loc="upper left", fontsize=8.3)

    # Panel B: 3-Vector Decode/Decrypt p99 Latency & Size annotation
    bars2 = ax2.bar(x, dec_p99, color=cols, edgecolor="#0f172a", lw=0.6, width=0.55)
    for b, val, bsize in zip(bars2, dec_p99, bytes_vec):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 0.0025,
            f"{val:.4f} ms\n({bsize} B/vec)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("p99 Decode / Decrypt Latency for K=3 (ms)")
    ax2.set_ylim(0, 0.085)
    ax2.set_title("(b) K=3 Decode / AES-256-GCM Overhead (Budget: < 1.0 ms)")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_quant_enc.png", dpi=300)
    plt.close(fig)


def make_fig4_budgets() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9))

    # Panel A: End-to-End Latency Budget (<= 300 ms)
    configs = ["GPU Pipeline\n(RTX 3050 + PG16)", "CPU Fallback\n(Colab CPU + PG16)"]
    ai_ms = np.array([19.2, 82.7])
    db_ms = np.array([13.7, 13.7])
    net_ms = np.array([15.0, 15.0])
    y = np.arange(len(configs))

    ax1.barh(y, ai_ms, color="#1d5eff", edgecolor="#0f172a", lw=0.5, label="AI (Det + Align + Emb)")
    ax1.barh(y, db_ms, left=ai_ms, color="#14804a", edgecolor="#0f172a", lw=0.5, label="DB + AES + Match (p99 @ 10 thr)")
    ax1.barh(y, net_ms, left=ai_ms + db_ms, color="#f59e0b", edgecolor="#0f172a", lw=0.5, label="Est. Intranet LAN RTT")
    ax1.axvline(300.0, color="#dc2626", linestyle="--", linewidth=1.5, label="NFR Ceiling (300 ms)")
    totals = ai_ms + db_ms + net_ms
    for i, tot in enumerate(totals):
        ax1.text(tot + 6, y[i], f"Total: {tot:.1f} ms", va="center", fontsize=8.8, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(configs)
    ax1.set_xlim(0, 340)
    ax1.set_xlabel("End-to-End Verification Latency (ms)")
    ax1.set_title("(a) End-to-End Latency Budget (Formula F2)")
    ax1.legend(loc="lower right", fontsize=7.6)

    # Panel B: RAM Footprint Budget (<= 500 MB)
    ram_labels = ["Proposed A2\n1:1 Only (5k users)", "Hypothetical 1:N\nHNSW fp32 (50k users)"]
    ai_ram = np.array([170.0, 170.0])
    pg_ram = np.array([182.3, 182.3])
    hnsw_ram = np.array([0.0, 545.0])
    y2 = np.arange(len(ram_labels))

    ax2.barh(y2, ai_ram, color="#1d5eff", edgecolor="#0f172a", lw=0.5, label="AI Runtime (~170 MB)")
    ax2.barh(y2, pg_ram, left=ai_ram, color="#14804a", edgecolor="#0f172a", lw=0.5, label="PostgreSQL 16 (182 MB)")
    ax2.barh(y2, hnsw_ram, left=ai_ram + pg_ram, color="#ef4444", edgecolor="#0f172a", lw=0.5, label="HNSW Index (545 MB)")
    ax2.axvline(500.0, color="#dc2626", linestyle="--", linewidth=1.5, label="NFR Ceiling (500 MB)")
    for i, tot in enumerate(ai_ram + pg_ram + hnsw_ram):
        col = "#14804a" if tot <= 500 else "#dc2626"
        ax2.text(tot + 12, y2[i], f"{tot:.0f} MB", va="center", fontsize=8.8, fontweight="bold", color=col)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(ram_labels)
    ax2.set_xlim(0, 1020)
    ax2.set_xlabel("Total System RAM Footprint (MB)")
    ax2.set_title("(b) System Memory Budget (Formula F3)")
    ax2.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_ram_budget.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_lfw_tradeoff()
    make_fig2_db_latency()
    make_fig3_quant_enc()
    make_fig4_budgets()
    print("Generated 4 publication figures in", OUT_DIR)
