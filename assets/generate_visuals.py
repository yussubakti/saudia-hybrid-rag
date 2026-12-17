"""
Generator 4 Diagram & Grafik Resolusi Tinggi (300 DPI) untuk Artikel Medium & Video YouTube
Proyek: Saudia Airlines Hybrid RAG & Big Data Analytics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analytics import FlightAnalyticsEngine

ASSETS_DIR = Path(__file__).resolve().parent

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

BG_DARK = "#0b1914"
CARD_BG = "#122920"
EMERALD = "#10b981"
SAUDIA_GREEN = "#006c35"
GOLD = "#d4af37"
CYAN = "#38bdf8"
RED = "#ef4444"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"


def draw_box(ax, x, y, w, h, title, subtitle="", border=EMERALD, bg=CARD_BG, title_color=TEXT_LIGHT):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.12,rounding_size=0.18",
        facecolor=bg,
        edgecolor=border,
        linewidth=2.0,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, color=title_color, fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, color=TEXT_MUTED, fontsize=8.5, ha="center", va="center", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, color=title_color, fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=GOLD):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=color, lw=2.0),
        zorder=5,
    )


def gen_diagram_architecture():
    fig, ax = plt.subplots(figsize=(15, 8), dpi=300)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ax.text(7.5, 7.55, "ARSITEKTUR HYBRID RAG — SAUDIA AIRLINES PASSENGER INTELLIGENCE",
            color=GOLD, fontsize=16, fontweight="bold", ha="center")
    ax.text(7.5, 7.12, "Integrasi Unstructured Policy Docs + Structured Big Data Parquet + PII Governance Guardrail",
            color=TEXT_MUTED, fontsize=10.5, ha="center")

    # Left: User & PII Guardrail
    draw_box(ax, 0.5, 4.6, 2.5, 1.5, "Penumpang / CS", "Pertanyaan Bahasa ID\n(Umrah, Bagasi, Delay)", border=CYAN)
    draw_box(ax, 0.5, 2.2, 2.5, 1.5, "PII Masking\nGuardrail (bdv14a)", "Redaksi Paspor, NIK,\nPNR, Email, Tiket 065", border=RED, bg="#2a1215")
    draw_arrow(ax, 1.75, 4.48, 1.75, 3.85, color=CYAN)

    # Center-top: Unstructured Path
    draw_box(ax, 4.0, 4.8, 3.4, 1.6, "Unstructured Retrieval", "Saudia Baggage, Zamzam,\nGACA SDR, PM 89/2015, AlFursan", border=EMERALD)
    draw_box(ax, 4.0, 2.8, 3.4, 1.4, "Prefect Ingestion DAG", "Extract -> PII Scan ->\nSemantic Chunk -> Vector Store", border="#34d399", bg="#0d221b")
    draw_arrow(ax, 5.7, 4.32, 5.7, 4.68, color=EMERALD)

    # Center-bottom: Structured Path
    draw_box(ax, 4.0, 0.7, 3.4, 1.6, "Structured Big Data\n(DuckDB + Parquet)", "12.000 Penerbangan ID-SA\nTime-Series + Isolation Forest", border=GOLD, bg="#26200d")

    # Arrows from PII Guardrail to both retrievers
    draw_arrow(ax, 3.12, 3.2, 3.88, 5.4, color=EMERALD)
    draw_arrow(ax, 3.12, 2.7, 3.88, 1.5, color=GOLD)

    # Fusion + Grounded LLM
    draw_box(ax, 8.4, 3.3, 2.8, 2.2, "Hybrid Context\nFusion + LLM", "Gemini 2.5 Flash /\nGrounded Synthesizer\n+ Abstention Guardrail", border=CYAN, bg="#0f2433")
    draw_arrow(ax, 7.52, 5.5, 8.28, 4.7, color=EMERALD)
    draw_arrow(ax, 7.52, 1.5, 8.28, 3.9, color=GOLD)

    # Output + Dashboard + Docker
    draw_box(ax, 12.1, 4.6, 2.4, 1.6, "Grounded Answer\n+ Sitasi Sumber", "Zero Hallucination\n& Audit Trail", border=EMERALD)
    draw_box(ax, 12.1, 2.4, 2.4, 1.6, "Streamlit Dashboard\n& Docker (bdv13)", "Chat + KPI Delay +\nEvaluasi RAGAS", border=GOLD)
    draw_arrow(ax, 11.32, 4.7, 11.98, 5.2, color=EMERALD)
    draw_arrow(ax, 11.32, 4.0, 11.98, 3.3, color=GOLD)

    # Footer badge
    ax.text(7.5, 0.2, "Cakupan Materi: bdv08a (Time-Series) • bdv08b (Isolation Forest) • bdv09–12a (Visualisasi) • bdv12b (Prefect) • bdv13 (Docker) • bdv14a (UU PDP) • bdv14b (RAG S2)",
            color="#a7f3d0", fontsize=8.8, ha="center")

    out = ASSETS_DIR / "02_hybrid_rag_architecture.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, facecolor=BG_DARK)
    plt.close(fig)
    print("Saved:", out)


def gen_diagram_timeseries_anomaly():
    eng = FlightAnalyticsEngine()
    ts = eng.get_monthly_timeseries()
    anom_df = eng.detect_anomalies_isolation_forest()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    fig.patch.set_facecolor(BG_DARK)

    # Panel 1: Monthly Time-Series
    ax1.set_facecolor(CARD_BG)
    colors = [GOLD if p == 1 else EMERALD for p in ts["is_peak_season"]]
    x = np.arange(len(ts))
    ax1.bar(x, ts["avg_delay_min"], color=colors, width=0.72, edgecolor="none")
    ax1.set_title("Tren Time-Series Rata-Rata Delay Bulanan (ID ↔ SA)", color=TEXT_LIGHT, fontsize=12.5, fontweight="bold", pad=12)
    ax1.set_ylabel("Rata-Rata Delay (Menit)", color=TEXT_LIGHT)
    ax1.set_xticks(x[::3])
    ax1.set_xticklabels(ts["year_month"].iloc[::3], rotation=35, color=TEXT_MUTED, fontsize=8.5)
    ax1.tick_params(axis="y", colors=TEXT_MUTED)
    ax1.grid(axis="y", linestyle="--", alpha=0.2, color=TEXT_MUTED)
    for spine in ax1.spines.values():
        spine.set_color("#1e3a2f")

    p_peak = patches.Patch(color=GOLD, label="Peak Season (Ramadhan, Haji, Des)")
    p_reg = patches.Patch(color=EMERALD, label="Musim Reguler")
    ax1.legend(handles=[p_peak, p_reg], facecolor=BG_DARK, edgecolor="#1e3a2f", labelcolor=TEXT_LIGHT, fontsize=8.5)

    # Panel 2: Isolation Forest Anomaly Scatter
    ax2.set_facecolor(CARD_BG)
    normal = anom_df[~anom_df["anomaly_flag"]].sample(1500, random_state=42)
    anom = anom_df[anom_df["anomaly_flag"]]

    ax2.scatter(normal["load_factor"] * 100, normal["delay_minutes"], c=EMERALD, alpha=0.35, s=16, label="Penerbangan Normal")
    ax2.scatter(anom["load_factor"] * 100, anom["delay_minutes"], c=RED, alpha=0.85, s=26, edgecolors="#fecaca", linewidths=0.4, label=f"Anomali Isolation Forest (n={len(anom)})")
    ax2.axhline(180, color=GOLD, linestyle="--", linewidth=1.5, label="Ambang Kompensasi GACA (180m / 50 SDR)")
    ax2.axhline(360, color="#fb923c", linestyle=":", linewidth=1.6, label="Ambang Hotel + 150 SDR (360m)")

    ax2.set_title("Deteksi Anomali Delay Ekstrem (Isolation Forest — bdv08b)", color=TEXT_LIGHT, fontsize=12.5, fontweight="bold", pad=12)
    ax2.set_xlabel("Load Factor Pesawat (%)", color=TEXT_LIGHT)
    ax2.set_ylabel("Durasi Keterlambatan (Menit)", color=TEXT_LIGHT)
    ax2.tick_params(colors=TEXT_MUTED)
    ax2.grid(linestyle="--", alpha=0.2, color=TEXT_MUTED)
    for spine in ax2.spines.values():
        spine.set_color("#1e3a2f")
    ax2.legend(facecolor=BG_DARK, edgecolor="#1e3a2f", labelcolor=TEXT_LIGHT, fontsize=8, loc="upper left")

    fig.suptitle("ANALITIK BIG DATA PENERBANGAN SAUDIA AIRLINES (N = 12.000 PENERBANGAN)", color=GOLD, fontsize=14.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS_DIR / "03_delay_timeseries_anomaly.png"
    plt.savefig(out, dpi=300, facecolor=BG_DARK)
    plt.close(fig)
    print("Saved:", out)


def gen_diagram_rag_benchmark():
    eval_file = PROJECT_ROOT / "data" / "rag_eval_results.json"
    ev = json.loads(eval_file.read_text(encoding="utf-8"))

    metrics = ["Context Precision\n(Hit@3)", "Answer\nRelevancy", "Faithfulness\n(Berbasis Bukti)", "OOD Abstention\n(Tolak Jebakan)"]
    rag_scores = [
        ev["context_precision_hit3"] * 100,
        ev["answer_relevancy"] * 100,
        ev["faithfulness"] * 100,
        ev["ood_abstention_accuracy"] * 100,
    ]
    # Baseline ilustrasi LLM generik tanpa RAG pada regulasi spesifik GACA/PM89/Saudia
    baseline_scores = [0.0, 58.0, 42.0, 20.0]

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(CARD_BG)

    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, baseline_scores, width=w, color="#64748b", label="LLM Generik Tanpa RAG (Ilustrasi Baseline)")
    b2 = ax.bar(x + w / 2, rag_scores, width=w, color=EMERALD, label="Saudia Hybrid RAG + Guardrail (Hasil Uji Sistem)")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", color=TEXT_MUTED, fontsize=9.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", color=GOLD, fontsize=10, fontweight="bold")

    ax.set_ylim(0, 115)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, color=TEXT_LIGHT, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Skor Evaluasi (%)", color=TEXT_LIGHT, fontsize=10.5)
    ax.tick_params(axis="y", colors=TEXT_MUTED)
    ax.grid(axis="y", linestyle="--", alpha=0.2, color=TEXT_MUTED)
    for spine in ax.spines.values():
        spine.set_color("#1e3a2f")

    ax.set_title("EVALUASI KUANTITATIF: SAUDIA HYBRID RAG vs LLM TANPA RAG (GOLDEN TEST SET, N=10)",
                 color=GOLD, fontsize=13, fontweight="bold", pad=16)
    ax.legend(facecolor=BG_DARK, edgecolor="#1e3a2f", labelcolor=TEXT_LIGHT, fontsize=9.5, loc="upper left")

    out = ASSETS_DIR / "04_rag_evaluation_benchmark.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, facecolor=BG_DARK)
    plt.close(fig)
    print("Saved:", out)


def gen_diagram_prefect_mlops():
    fig, ax = plt.subplots(figsize=(14, 5.2), dpi=300)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(7.0, 4.7, "PIPELINE ORCHESTRATION (PREFECT) & MLOPS DEPLOYMENT (DOCKER)",
            color=GOLD, fontsize=15, fontweight="bold", ha="center")
    ax.text(7.0, 4.25, "Automasi End-to-End dari Pembaruan Regulasi hingga Layanan Dashboard Produksi (bdv12b, bdv13, bdv14a)",
            color=TEXT_MUTED, fontsize=10, ha="center")

    steps = [
        ("1. Extract Docs", "5 Dokumen Resmi\nSaudia/GACA/PM89", EMERALD),
        ("2. PII Scan", "Masking Paspor,\nNIK, PNR, Email", RED),
        ("3. Chunking", "Semantic Section\nSplitting", CYAN),
        ("4. Vector Index", "TF-IDF / Chroma\n+ Parquet Sync", EMERALD),
        ("5. Docker Deploy", "Containerized\nStreamlit + RAG", GOLD),
    ]

    w = 2.2
    h = 2.0
    start_x = 0.5
    gap = 0.5
    for i, (t, sub, col) in enumerate(steps):
        cx = start_x + i * (w + gap)
        draw_box(ax, cx, 1.4, w, h, t, sub, border=col)
        if i < len(steps) - 1:
            draw_arrow(ax, cx + w + 0.08, 2.4, cx + w + gap - 0.08, 2.4, color=GOLD)

    ax.text(7.0, 0.55, "Prefect Flow: Retry Otomatis • Logging Terstruktur • Reproducible Build via `docker compose up --build`",
            color="#a7f3d0", fontsize=9.5, ha="center")

    out = ASSETS_DIR / "05_prefect_governance_flow.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, facecolor=BG_DARK)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    gen_diagram_architecture()
    gen_diagram_timeseries_anomaly()
    gen_diagram_rag_benchmark()
    gen_diagram_prefect_mlops()
