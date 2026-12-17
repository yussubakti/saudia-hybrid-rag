# ✈️ Saudia Airlines Hybrid RAG & Passenger Experience Intelligence

Proyek UAS **Big Data Analytics & Visualization** (Magister Teknik Informatika) sekaligus *Proof-of-Concept* (PoC) penelitian tesis S2 tentang penerapan **Hybrid Retrieval-Augmented Generation (RAG)** pada domain layanan penumpang & operasional Umrah/Haji **Saudia Airlines** rute Indonesia ↔ Arab Saudi.

![Arsitektur Hybrid RAG Saudia Airlines](assets/02_hybrid_rag_architecture.png)

## 🎯 Mengapa Proyek Ini Dibuat?
1. **Regulasi Lintas Yurisdiksi yang Kompleks:** Penumpang Saudia rute Indonesia–Arab Saudi (CGK/SUB/KNO/UPG ↔ JED/MED/RUH) tunduk pada kebijakan maskapai (bagasi, Air Zamzam 5L, AlFursan), regulasi **GACA Arab Saudi** (kompensasi berbasis SDR), dan **Permenhub PM 89/2015**.
2. **Risiko Halusinasi LLM Generik:** Menanyakan angka kompensasi atau aturan Zamzam ke LLM standar tanpa basis dokumen berisiko menghasilkan jawaban keliru (*hallucination*).
3. **Integrasi Big Data + GenAI:** Hybrid RAG menggabungkan pencarian dokumen regulasi (*unstructured*) dengan analitik **12.000 data penerbangan** berformat **Apache Parquet** via **DuckDB** (*structured*), lengkap dengan deteksi anomali **Isolation Forest** dan **PII Masking Guardrail**.

## 🧩 Pemetaan ke Materi Perkuliahan (`bdv08a` – `bdv14b`)
| Materi | Implementasi di Proyek | File Utama |
|---|---|---|
| `bdv08a` Time-Series Analytics | Tren keterlambatan bulanan rute ID–SA (musim Ramadhan, Haji, akhir tahun) | `src/analytics.py` |
| `bdv08b` Anomaly Detection | Deteksi delay ekstrem dengan **Isolation Forest** | `src/analytics.py` |
| `bdv09–12a` Visualisasi & Dashboard | Dashboard interaktif **Streamlit + Plotly** | `app.py` |
| `bdv12b` Pipeline Orchestration | Alur ETL & indexing dokumen menggunakan **Prefect Flow** | `src/ingest_pipeline.py` |
| `bdv13` Containerization & MLOps | Packaging layanan menggunakan **Dockerfile & Docker Compose** | `Dockerfile`, `docker-compose.yml` |
| `bdv14a` Data Governance & Privacy | **PII Masking** otomatis (Paspor, NIK, PNR, Email, Tiket `065-xxx`) | `src/pii_masking.py` |
| `bdv14b` Emerging Trends & Tesis S2 | **Hybrid RAG** + Evaluasi kuantitatif (Hit@3, Faithfulness, Abstention) | `src/rag_engine.py`, `src/evaluate_rag.py` |

## 🚀 Cara Menjalankan Lokal (Windows PowerShell)
```powershell
cd saudia_rag_project
.\.venv\Scripts\Activate.ps1

# 1. Generate 12.000 data penerbangan sintetis (Apache Parquet)
python data/generate_synthetic_flights.py

# 2. Jalankan Prefect Ingestion Pipeline (Extract -> PII Check -> Chunk -> Vector Index)
python src/ingest_pipeline.py

# 3. Jalankan Evaluasi RAG (Golden Test Set)
python src/evaluate_rag.py

# 4. (Opsional) Salin .env.example menjadi .env dan isi GEMINI_API_KEY
# 5. Jalankan Dashboard Streamlit
streamlit run app.py
```

## 🐳 Cara Menjalankan via Docker
```bash
docker compose up --build
```
Lalu buka `http://localhost:8501`.

## 🔒 Catatan Privasi & Etika Data
Seluruh dokumen kebijakan bersumber dari informasi publik resmi (Saudia Airlines, GACA, Kemenhub RI), dan dataset penerbangan merupakan **100% data sintetis realistis**. Tidak ada data internal rahasia maupun data pribadi penumpang asli yang digunakan.
