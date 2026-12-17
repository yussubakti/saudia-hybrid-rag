"""
Hybrid RAG Engine untuk Saudia Airlines Passenger Experience & Umrah/Haji.

Menggabungkan:
1. Unstructured Retrieval: pencarian semantik/leksikal pada dokumen resmi Saudia, GACA, & PM 89/2015.
2. Structured Retrieval: agregasi analitik real-time via DuckDB di atas dataset Parquet rute ID-SA.
3. PII Masking Guardrail: penyamaran data pribadi sebelum diproses LLM (bdv14a).
4. Grounded Generation: Gemini API (google-genai) dengan sitasi sumber wajib + abstention untuk pertanyaan di luar domain.
"""

from __future__ import annotations

import json
import os
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

from analytics import FlightAnalyticsEngine
from pii_masking import mask_pii, MaskingReport


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "data" / "vector_store"

OPERATIONAL_KEYWORDS = [
    "delay", "terlambat", "rute", "cgk", "jed", "med", "sub", "kno", "upg", "ruh",
    "statistik", "berapa", "paling sering", "musim", "ramadhan", "haji", "zamzam",
    "anomali", "rata-rata", "otp", "on-time", "penerbangan",
]

DOMAIN_SYNONYMS = {
    "zamzam": "zamzam air galon 5 liter umrah haji gaca",
    "koper": "bagasi koper checked baggage kg piece",
    "bagasi": "bagasi checked baggage cabin kg piece dimensi",
    "kompensasi": "kompensasi ganti rugi sdr gaca pm 89 2015 delay refund",
    "delay": "delay keterlambatan jam menit kompensasi sdr makan hotel",
    "batal": "pembatalan cancellation refund kompensasi 150 200",
    "alfursan": "alfursan silver gold skyteam miles lounge extra baggage",
    "refund": "refund pengembalian tiket pembatalan 2 jam",
    "kabin": "kabin hand baggage 7 kg cairan 100 ml",
}


@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    doc_title: str
    section: str
    text: str
    score: float


@dataclass
class RAGResponse:
    query: str
    sanitized_query: str
    pii_report: MaskingReport
    answer: str
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    structured_context: Optional[str] = None
    abstained: bool = False
    engine_mode: str = "grounded_local"
    confidence: float = 0.0


class SaudiaHybridRAG:
    def __init__(self, index_dir: Path = INDEX_DIR):
        self.index_dir = Path(index_dir)
        chunks_file = self.index_dir / "chunks.json"
        tfidf_file = self.index_dir / "tfidf_index.pkl"
        if not chunks_file.exists() or not tfidf_file.exists():
            raise FileNotFoundError(
                "Vector index belum dibuat. Jalankan `python src/ingest_pipeline.py` terlebih dahulu."
            )

        self.chunks: List[Dict[str, Any]] = json.loads(chunks_file.read_text(encoding="utf-8"))
        with open(tfidf_file, "rb") as f:
            data = pickle.load(f)
        self.vectorizer = data["vectorizer"]
        self.matrix = data["matrix"]

        try:
            self.analytics: Optional[FlightAnalyticsEngine] = FlightAnalyticsEngine()
        except Exception:
            self.analytics = None

    def _expand_query(self, query: str) -> str:
        q_lower = query.lower()
        extras = [v for k, v in DOMAIN_SYNONYMS.items() if k in q_lower]
        return f"{query} {' '.join(extras)}".strip()

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        expanded = self._expand_query(query)
        q_vec = self.vectorizer.transform([expanded])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        ranked_idx = np.argsort(sims)[::-1]

        # Source Diversity (MMR-lite): batasi maks 1-2 chunk per file agar cakupan lintas regulasi seimbang
        results: List[RetrievedChunk] = []
        source_counts: Dict[str, int] = {}
        for idx in ranked_idx:
            c = self.chunks[int(idx)]
            src = c["source"]
            if source_counts.get(src, 0) >= 2:
                continue
            source_counts[src] = source_counts.get(src, 0) + 1
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    source=src,
                    doc_title=c["doc_title"],
                    section=c["section"],
                    text=c["text"],
                    score=float(round(sims[int(idx)], 4)),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def _needs_structured_data(self, query: str) -> bool:
        q_lower = query.lower()
        return any(kw in q_lower for kw in OPERATIONAL_KEYWORDS)

    def _generate_with_gemini(self, prompt: str, api_key: str) -> Optional[str]:
        try:
            from google import genai  # type: ignore
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return resp.text
        except Exception:
            return None

    def _generate_grounded_local(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        structured_ctx: Optional[str],
    ) -> str:
        """
        Synthesizer lokal berbasis bukti (zero hallucination fallback) ketika GEMINI_API_KEY
        belum dipasang. Menjawab langsung dari potongan regulasi & data operasional terverifikasi.
        """
        lines = ["Berdasarkan dokumen regulasi resmi Saudia Airlines / GACA / Kemenhub yang ditemukan:"]
        for i, ch in enumerate(chunks, 1):
            # Ambil 3-4 baris paling informatif dari chunk
            body_lines = [ln.strip() for ln in ch.text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            snippet = "\n".join(f"  {ln}" for ln in body_lines[:5])
            lines.append(f"\n**{i}. {ch.section}** *(Sumber: `{ch.source}` — skor relevansi {ch.score:.2f})*\n{snippet}")

        if structured_ctx:
            lines.append("\n**Konteks Analitik Data Penerbangan (DuckDB / Parquet):**")
            for ln in structured_ctx.splitlines()[1:5]:
                lines.append(ln)

        lines.append(
            "\n> *Catatan Tata Kelola: Jawaban ini 100% berdasar pada knowledge base terverifikasi tanpa fabrikasi di luar dokumen.*"
        )
        return "\n".join(lines)

    def ask(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.20,
        api_key: Optional[str] = None,
    ) -> RAGResponse:
        # 1. Privacy Guardrail (bdv14a)
        pii_rep = mask_pii(query)
        clean_q = pii_rep.masked_text

        # 2. Unstructured Retrieval
        retrieved = self.retrieve(clean_q, top_k=top_k)
        best_score = retrieved[0].score if retrieved else 0.0

        # 3. Abstention / Anti-Hallucination Guardrail
        if best_score < min_score:
            return RAGResponse(
                query=query,
                sanitized_query=clean_q,
                pii_report=pii_rep,
                answer=(
                    "Maaf, informasi yang Anda tanyakan **tidak ditemukan** di dalam basis pengetahuan resmi "
                    "Saudia Airlines, regulasi GACA, maupun Permenhub PM 89/2015 yang terindeks pada sistem ini. "
                    "Untuk mencegah halusinasi informasi penerbangan, sistem menolak mengarang jawaban. "
                    "Silakan hubungi Saudia Customer Care resmi atau ajukan pertanyaan seputar bagasi, Air Zamzam, "
                    "kompensasi delay GACA/PM 89, AlFursan, atau analitik rute Indonesia–Arab Saudi."
                ),
                retrieved_chunks=retrieved,
                structured_context=None,
                abstained=True,
                engine_mode="abstention_guardrail",
                confidence=best_score,
            )

        # 4. Structured Retrieval (DuckDB) bila relevan
        structured_ctx = None
        if self.analytics and self._needs_structured_data(clean_q):
            structured_ctx = self.analytics.answer_structured_context(clean_q)

        # 5. Generation (Gemini API jika key tersedia, atau Grounded Local Synthesizer)
        key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        context_block = "\n\n".join(
            f"[SUMBER: {c.source} | BAGIAN: {c.section}]\n{c.text}"
            for c in retrieved
        )
        if structured_ctx:
            context_block += f"\n\n{structured_ctx}"

        system_prompt = (
            "Anda adalah Asisten AI resmi untuk domain Passenger Experience & Umrah/Haji Saudia Airlines.\n"
            "ATURAN KETAT:\n"
            "1. Jawab HANYA berdasarkan KONTEKS yang diberikan di bawah ini dalam Bahasa Indonesia yang jelas dan rapi.\n"
            "2. Wajib sertakan sitasi sumber (nama file/regulasi) untuk setiap poin ketentuan.\n"
            "3. Jika informasi tidak ada dalam konteks, nyatakan dengan jujur bahwa informasi tidak tersedia.\n"
            "4. Jangan pernah mengarang angka kompensasi, berat bagasi, atau aturan visa.\n\n"
            f"KONTEKS TERVERIFIKASI:\n{context_block}\n\n"
            f"PERTANYAAN PENUMPANG:\n{clean_q}"
        )

        answer = None
        mode = "grounded_local"
        if key:
            answer = self._generate_with_gemini(system_prompt, key)
            if answer:
                mode = "gemini-2.5-flash"

        if not answer:
            answer = self._generate_grounded_local(clean_q, retrieved, structured_ctx)

        return RAGResponse(
            query=query,
            sanitized_query=clean_q,
            pii_report=pii_rep,
            answer=answer,
            retrieved_chunks=retrieved,
            structured_context=structured_ctx,
            abstained=False,
            engine_mode=mode,
            confidence=best_score,
        )


if __name__ == "__main__":
    rag = SaudiaHybridRAG()
    for q in [
        "Bolehkah saya memasukkan air Zamzam 5 liter ke dalam koper bagasi?",
        "Pesawat Saudia CGK-JED saya delay 4 jam, berapa kompensasi GACA dan PM 89/2015?",
        "Berapa harga tiket konser Coldplay di Riyadh bulan depan?",
    ]:
        res = rag.ask(q)
        print("=" * 70)
        print("Q:", q)
        print("Mode:", res.engine_mode, "| Abstained:", res.abstained, "| Conf:", res.confidence)
        print(res.answer[:450], "...\n")
