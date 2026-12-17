"""
Pipeline Orchestration dengan Prefect (Materi bdv12b):
Alur DAG: Extract Knowledge Base -> PII Governance Check (bdv14a) -> Chunking -> Build Vector Index.

Dapat dijalankan via CLI:
    python src/ingest_pipeline.py
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List

from prefect import flow, task, get_run_logger
from sklearn.feature_extraction.text import TfidfVectorizer

from pii_masking import mask_pii


PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"
INDEX_DIR = PROJECT_ROOT / "data" / "vector_store"


@task(name="extract-knowledge-docs", retries=2, retry_delay_seconds=3)
def extract_documents(kb_dir: Path = KB_DIR) -> List[Dict[str, str]]:
    logger = get_run_logger()
    docs = []
    for path in sorted(kb_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        title_line = content.splitlines()[0].lstrip("# ").strip() if content else path.stem
        docs.append({
            "source": path.name,
            "title": title_line,
            "content": content,
        })
    logger.info(f"Berhasil mengekstrak {len(docs)} dokumen kebijakan dari {kb_dir}")
    return docs


@task(name="governance-pii-scan")
def sanitize_documents(docs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    logger = get_run_logger()
    sanitized = []
    total_pii = 0
    for d in docs:
        report = mask_pii(d["content"])
        total_pii += report.total_redacted
        sanitized.append({**d, "content": report.masked_text})
    logger.info(f"PII Governance Scan selesai. Total entitas sensitif disamarkan: {total_pii}")
    return sanitized


@task(name="semantic-section-chunking")
def chunk_documents(docs: List[Dict[str, str]], max_chars: int = 750) -> List[Dict[str, Any]]:
    """
    Memecah dokumen berdasarkan heading Markdown (## / ###) agar batas aturan regulasi
    tetap utuh dan tidak terpotong di tengah pasal/ketentuan.
    """
    logger = get_run_logger()
    chunks: List[Dict[str, Any]] = []
    chunk_id = 0

    for doc in docs:
        sections = re.split(r"(?=\n##\s)", doc["content"])
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            lines = sec.splitlines()
            sec_header = lines[0].lstrip("# ").strip()

            if len(sec) <= max_chars:
                chunk_id += 1
                chunks.append({
                    "chunk_id": f"CHK-{chunk_id:03d}",
                    "source": doc["source"],
                    "doc_title": doc["title"],
                    "section": sec_header,
                    "text": sec,
                })
            else:
                # Split by paragraph within long section
                paras = [p.strip() for p in sec.split("\n\n") if p.strip()]
                buf = ""
                for p in paras:
                    if len(buf) + len(p) + 2 > max_chars and buf:
                        chunk_id += 1
                        chunks.append({
                            "chunk_id": f"CHK-{chunk_id:03d}",
                            "source": doc["source"],
                            "doc_title": doc["title"],
                            "section": sec_header,
                            "text": buf.strip(),
                        })
                        buf = f"[{sec_header}]\n{p}"
                    else:
                        buf = f"{buf}\n\n{p}" if buf else p
                if buf.strip():
                    chunk_id += 1
                    chunks.append({
                        "chunk_id": f"CHK-{chunk_id:03d}",
                        "source": doc["source"],
                        "doc_title": doc["title"],
                        "section": sec_header,
                        "text": buf.strip(),
                    })

    logger.info(f"Total chunks dihasilkan: {len(chunks)} potongan regulasi terstruktur.")
    return chunks


@task(name="build-vector-store")
def build_vector_index(chunks: List[Dict[str, Any]], index_dir: Path = INDEX_DIR) -> str:
    logger = get_run_logger()
    index_dir.mkdir(parents=True, exist_ok=True)

    corpus = [
        f"{c['doc_title']} {c['section']} {c['text']}"
        for c in chunks
    ]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        lowercase=True,
    )
    matrix = vectorizer.fit_transform(corpus)

    with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    with open(index_dir / "tfidf_index.pkl", "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix}, f)

    # Jika ChromaDB tersedia di environment, sinkronkan juga ke ChromaDB persisten
    chroma_status = "TF-IDF Cosine Store"
    try:
        import chromadb  # type: ignore
        client = chromadb.PersistentClient(path=str(index_dir / "chroma_db"))
        try:
            client.delete_collection("saudia_policies")
        except Exception:
            pass
        col = client.create_collection("saudia_policies")
        col.add(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"], "section": c["section"], "doc_title": c["doc_title"]} for c in chunks],
        )
        chroma_status = "ChromaDB + TF-IDF Hybrid Store"
    except Exception:
        pass

    logger.info(f"Vector index tersimpan di {index_dir} ({chroma_status}).")
    return str(index_dir)


@flow(name="saudia-rag-ingestion-pipeline", log_prints=True)
def run_ingestion_pipeline() -> Dict[str, Any]:
    docs = extract_documents()
    clean_docs = sanitize_documents(docs)
    chunks = chunk_documents(clean_docs)
    index_path = build_vector_index(chunks)
    return {
        "documents": len(clean_docs),
        "chunks": len(chunks),
        "index_path": index_path,
    }


if __name__ == "__main__":
    summary = run_ingestion_pipeline()
    print("Pipeline Summary:", summary)
