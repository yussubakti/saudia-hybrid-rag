"""
Saudia Airlines Hybrid RAG & Passenger Experience Intelligence Dashboard
(Streamlit + Plotly + DuckDB + Isolation Forest + Prefect + PII Governance)

Jalankan:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Tambahkan folder src ke path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analytics import FlightAnalyticsEngine
from pii_masking import mask_pii
from rag_engine import SaudiaHybridRAG


st.set_page_config(
    page_title="Saudia Airlines Hybrid RAG & Big Data Analytics",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS bertema Saudia Emerald Green & Gold
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #004d2c 0%, #006c35 60%, #0a2e1d 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #ffffff;
        border-left: 6px solid #c5a059;
        margin-bottom: 1.2rem;
    }
    .main-header h1 { margin: 0; font-size: 1.7rem; color: #ffffff; }
    .main-header p { margin: 0.35rem 0 0 0; color: #d1fae5; font-size: 0.95rem; }
    .kpi-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #006c35;
        border-radius: 10px;
        padding: 0.9rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engines():
    rag = SaudiaHybridRAG()
    analytics = FlightAnalyticsEngine()
    return rag, analytics


rag, analytics = load_engines()

# Sidebar
with st.sidebar:
    st.markdown("### ✈️ Saudia Hybrid RAG")
    st.caption("Proyek UAS Big Data Analytics & PoC Tesis S2")
    st.divider()

    api_key = st.text_input(
        "Gemini API Key (Opsional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Jika diisi, generasi jawaban menggunakan Gemini 2.5 Flash. Jika kosong, menggunakan Grounded Local Synthesizer.",
    )
    top_k = st.slider("Top-K Dokumen Diambil", min_value=1, max_value=5, value=3)
    st.divider()
    st.markdown("**Cakupan Materi Big Data:**")
    st.markdown(
        "- `bdv08a` Time-Series Delay ID–SA\n"
        "- `bdv08b` Isolation Forest Anomaly\n"
        "- `bdv09–12a` Visual Analytics & Dashboard\n"
        "- `bdv12b` Prefect Pipeline Orchestration\n"
        "- `bdv13` Docker Containerization\n"
        "- `bdv14a` PII Masking (UU PDP & GACA)\n"
        "- `bdv14b` Hybrid RAG & Evaluasi S2"
    )

# Header
st.markdown(
    """
    <div class="main-header">
        <h1>✈️ Saudia Airlines Hybrid RAG & Passenger Experience Intelligence</h1>
        <p>Integrasi Regulasi Resmi Saudia / GACA / PM 89-2015 + Analitik Big Data Penerbangan Rute Indonesia ↔ Arab Saudi (12.000 Penerbangan)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "💬 Hybrid RAG Assistant",
    "📊 Time-Series & Anomaly Analytics",
    "🧪 Evaluasi RAG & Benchmark",
    "🛡️ PII Governance Sandbox",
])

# ==============================================================================
# TAB 1: HYBRID RAG ASSISTANT
# ==============================================================================
with tab1:
    st.subheader("Tanya Jawab Berbasis Bukti (Regulasi + Data Operasional)")
    st.caption(
        "Setiap pertanyaan otomatis melewati PII Masking Guardrail, pencarian dokumen regulasi, "
        "dan agregasi DuckDB Parquet bila menyangkut statistik rute/delay."
    )

    sample_questions = [
        "Bolehkah jamaah Umrah memasukkan botol air Zamzam 5 liter ke dalam koper pakaian?",
        "Pesawat Saudia CGK-JED saya delay 4 jam, apa hak kompensasi saya menurut GACA dan PM 89/2015?",
        "Rute mana di koridor Indonesia-Arab Saudi yang rata-rata delay tertinggi dan bagaimana aturan kompensasinya?",
        "Apa kelebihan member AlFursan Gold dibanding Silver untuk bagasi tambahan?",
        "Halo CS, paspor saya C1234567, email budi@gmail.com, PNR SV9X2K. Kalau delay lebih dari 6 jam apakah dapat hotel?",
        "Siapa pencetak gol terbanyak Liga Arab Saudi musim ini? (Tes Anti-Halusinasi)",
    ]

    selected_sample = st.selectbox("Pilih contoh pertanyaan cepat:", ["-- Ketik pertanyaan sendiri --"] + sample_questions)
    default_q = "" if selected_sample.startswith("--") else selected_sample

    query = st.text_area("Pertanyaan Penumpang / Petugas CS:", value=default_q, height=85)
    ask_btn = st.button("🔍 Proses dengan Hybrid RAG", type="primary")

    if ask_btn and query.strip():
        with st.spinner("Menjalankan PII Guardrail → Retrieval → DuckDB Analytics → Generation..."):
            res = rag.ask(query.strip(), top_k=top_k, api_key=api_key)

        if res.pii_report.total_redacted > 0:
            st.warning(
                f"🛡️ **PII Guardrail Aktif:** {res.pii_report.total_redacted} entitas pribadi terdeteksi dan disamarkan "
                f"({res.pii_report.redactions}) sebelum dikirim ke model.\n\n"
                f"**Sanitized Query:** `{res.sanitized_query}`"
            )

        col_ans, col_meta = st.columns([2.2, 1])
        with col_ans:
            if res.abstained:
                st.error(res.answer)
            else:
                st.success(f"Mode Generasi: `{res.engine_mode}` | Confidence Score: `{res.confidence:.2f}`")
                st.markdown(res.answer)

        with col_meta:
            st.markdown("#### 📚 Sumber Dokumen (Citations)")
            for ch in res.retrieved_chunks:
                with st.expander(f"{ch.chunk_id} • {ch.source} (skor {ch.score:.2f})"):
                    st.caption(f"Bagian: {ch.section}")
                    st.write(ch.text)

            if res.structured_context:
                st.markdown("#### 🗄️ Konteks DuckDB (Parquet)")
                st.code(res.structured_context, language="text")


# ==============================================================================
# TAB 2: BIG DATA TIME-SERIES & ANOMALY ANALYTICS (bdv08a, bdv08b, bdv09-12a)
# ==============================================================================
with tab2:
    kpi = analytics.get_kpi_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Penerbangan (2024–2025)", f"{int(kpi['total_flights']):,}")
    c2.metric("On-Time Performance (<30m)", f"{kpi['otp_pct']}%")
    c3.metric("Eligible Kompensasi GACA (≥3j)", f"{int(kpi['gaca_comp_flights']):,}", f"{kpi['gaca_comp_pct']}%")
    c4.metric("Total Galon Air Zamzam (5L)", f"{int(kpi['total_zamzam_gallons']):,}")

    st.divider()
    col_ts, col_route = st.columns([1.4, 1])

    with col_ts:
        st.markdown("#### 📈 Tren Time-Series Rata-Rata Delay Bulanan (bdv08a)")
        ts_df = analytics.get_monthly_timeseries()
        ts_df["Musim"] = ts_df["is_peak_season"].map({1: "Peak Season (Ramadhan/Haji/Des)", 0: "Reguler"})
        fig_ts = px.bar(
            ts_df,
            x="year_month",
            y="avg_delay_min",
            color="Musim",
            color_discrete_map={"Peak Season (Ramadhan/Haji/Des)": "#c5a059", "Reguler": "#006c35"},
            labels={"year_month": "Bulan", "avg_delay_min": "Rata-rata Delay (Menit)"},
            height=360,
        )
        fig_ts.update_layout(margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig_ts, use_container_width=True)

    with col_route:
        st.markdown("#### 🛫 Ranking Delay per Rute ID ↔ SA")
        route_df = analytics.get_route_summary()
        fig_r = px.bar(
            route_df.sort_values("avg_delay_min", ascending=True),
            x="avg_delay_min",
            y="route",
            orientation="h",
            color="gaca_3h_pct",
            color_continuous_scale="YlGn",
            labels={"avg_delay_min": "Rata-rata Delay (Menit)", "route": "Rute", "gaca_3h_pct": "% Delay ≥3j"},
            height=360,
        )
        fig_r.update_layout(margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_r, use_container_width=True)

    st.divider()
    st.markdown("#### 🚨 Deteksi Anomali Delay Ekstrem dengan Isolation Forest (bdv08b)")
    anom_df = analytics.detect_anomalies_isolation_forest()
    anom_only = anom_df[anom_df["anomaly_flag"]].sort_values("delay_minutes", ascending=False)

    col_sc, col_tbl = st.columns([1.3, 1])
    with col_sc:
        sample_plot = pd.concat([
            anom_df[~anom_df["anomaly_flag"]].sample(min(1500, len(anom_df)), random_state=42),
            anom_only,
        ])
        sample_plot["Status"] = sample_plot["anomaly_flag"].map({True: "Anomali (Isolation Forest)", False: "Normal"})
        fig_anom = px.scatter(
            sample_plot,
            x="load_factor",
            y="delay_minutes",
            color="Status",
            hover_data=["flight_id", "route", "delay_reason", "gaca_tier"],
            color_discrete_map={"Anomali (Isolation Forest)": "#dc2626", "Normal": "#006c35"},
            opacity=0.65,
            labels={"load_factor": "Load Factor Pesawat", "delay_minutes": "Durasi Delay (Menit)"},
            height=360,
        )
        fig_anom.add_hline(y=180, line_dash="dash", line_color="#c5a059", annotation_text="Ambang Kompensasi GACA (180m / 50 SDR)")
        fig_anom.add_hline(y=360, line_dash="dot", line_color="#dc2626", annotation_text="Ambang Hotel + 150 SDR (360m)")
        st.plotly_chart(fig_anom, use_container_width=True)

    with col_tbl:
        st.markdown(f"**Top 10 Kejadian Anomali Terdeteksi** (Total: {len(anom_only)} penerbangan)")
        st.dataframe(
            anom_only[["flight_id", "route", "delay_minutes", "delay_reason", "gaca_tier"]].head(10),
            use_container_width=True,
            hide_index=True,
        )


# ==============================================================================
# TAB 3: EVALUASI RAG (bdv14b)
# ==============================================================================
with tab3:
    st.subheader("Benchmark Evaluasi Kuantitatif RAG (Golden Test Set — 10 Skenario)")
    eval_file = PROJECT_ROOT / "data" / "rag_eval_results.json"

    if eval_file.exists():
        ev = json.loads(eval_file.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Context Precision (Hit@3)", f"{ev['context_precision_hit3']*100:.1f}%")
        m2.metric("Answer Relevancy", f"{ev['answer_relevancy']*100:.1f}%")
        m3.metric("Faithfulness", f"{ev['faithfulness']*100:.1f}%")
        m4.metric("Hallucination Rate", f"{ev['hallucination_rate']*100:.1f}%")

        st.markdown("#### Rincian Pengujian per Skenario")
        st.dataframe(pd.DataFrame(ev["details"]), use_container_width=True, hide_index=True)
    else:
        st.info("File evaluasi belum tersedia. Jalankan `python src/evaluate_rag.py` terlebih dahulu.")


# ==============================================================================
# TAB 4: PII GOVERNANCE SANDBOX (bdv14a)
# ==============================================================================
with tab4:
    st.subheader("Simulasi Data Governance & PII Masking (UU PDP & GACA Privacy)")
    st.caption("Uji penyamaran otomatis data sensitif penumpang sebelum teks masuk ke LLM atau Vector Store.")

    raw_input = st.text_area(
        "Masukkan contoh pesan keluhan penumpang yang mengandung data pribadi:",
        value=(
            "Assalamualaikum CS Saudia, nama saya Ahmad Fauzi (email: ahmad.fauzi@mail.com, HP +6281298765432). "
            "Nomor paspor saya E4589210, NIK 3201011508880002, tiket 065-8812345678, PNR: SV7K9M. "
            "Pesawat SV817 CGK-JED saya delay 5 jam, bagaimana klaim GACA saya?"
        ),
        height=110,
    )
    if st.button("🛡️ Jalankan PII Masking"):
        rep = mask_pii(raw_input)
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Teks Asli (Berisiko Kebocoran PII):**")
            st.error(raw_input)
        with c_right:
            st.markdown("**Teks Setelah Redaksi (Aman untuk LLM):**")
            st.success(rep.masked_text)
        st.json({"total_redacted": rep.total_redacted, "breakdown": rep.redactions})
