"""
Modul Evaluasi RAG (Berbasis Framework RAGAS-style Metrics untuk Riset S2 — bdv14b).

Menguji sistem Hybrid RAG pada Golden Test Set (10 skenario dunia nyata Saudia Airlines,
termasuk 2 pertanyaan jebakan / out-of-domain untuk mengukur Hallucination Prevention).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

from rag_engine import SaudiaHybridRAG


GOLDEN_DATASET: List[Dict[str, Any]] = [
    {
        "id": "Q01",
        "category": "Zamzam Policy",
        "question": "Bolehkah jamaah Umrah memasukkan botol air Zamzam 5 liter ke dalam koper pakaian?",
        "expected_source": "02_saudia_zamzam_umrah_hajj.md",
        "expected_keywords": ["dilarang", "koper", "5 liter", "terpisah"],
        "is_out_of_domain": False,
    },
    {
        "id": "Q02",
        "category": "Baggage Allowance",
        "question": "Berapa kuota bagasi tercatat dan bagasi kabin untuk Guest Class Economy Saudia Airlines?",
        "expected_source": "01_saudia_baggage_policy.md",
        "expected_keywords": ["23 kg", "7 kg", "2 koper"],
        "is_out_of_domain": False,
    },
    {
        "id": "Q03",
        "category": "GACA Delay Rights",
        "question": "Pesawat Saudia JED-CGK saya delay 4 jam, berapa kompensasi SDR menurut regulasi GACA?",
        "expected_source": "03_gaca_passenger_rights.md",
        "expected_keywords": ["50 sdr", "makanan", "3"],
        "is_out_of_domain": False,
    },
    {
        "id": "Q04",
        "category": "GACA Extreme Delay",
        "question": "Kalau penerbangan Saudia tertunda lebih dari 6 jam, apakah dapat hotel dan berapa SDR?",
        "expected_source": "03_gaca_passenger_rights.md",
        "expected_keywords": ["150 sdr", "hotel", "6 jam"],
        "is_out_of_domain": False,
    },
    {
        "id": "Q05",
        "category": "Dual Jurisdiction (ID-SA)",
        "question": "Apa perbedaan kompensasi delay di atas 4 jam antara Permenhub PM 89/2015 dan GACA?",
        "expected_source": "04_kemenhub_pm89_2015_delay.md",
        "expected_keywords": ["300.000", "50 sdr", "pm 89"],
        "is_out_of_domain": False,
    },
    {
        "id": "Q06",
        "category": "AlFursan Loyalty",
        "question": "Apa kelebihan member AlFursan Gold dibanding Silver untuk bagasi tambahan dan bonus miles?",
        "expected_source": "05_saudia_alfursan_loyalty.md",
        "expected_keywords": ["50%", "25%", "1 koper tambahan"],
        "is_out_of_domain": False,
    },
    {
        "id": "Q07",
        "category": "Lost Baggage Liability",
        "question": "Berapa batas maksimum ganti rugi bagasi hilang atau rusak menurut GACA?",
        "expected_source": "03_gaca_passenger_rights.md",
        "expected_keywords": ["1.288 sdr", "montreal"],
        "is_out_of_domain": False,
    },
    {
        "id": "Q08",
        "category": "Hybrid Operational + Policy",
        "question": "Rute mana di koridor Indonesia-Arab Saudi yang rata-rata delay tertinggi dan bagaimana hak kompensasinya?",
        "expected_source": "03_gaca_passenger_rights.md",
        "expected_keywords": ["sdr", "rata-rata", "delay"],
        "is_out_of_domain": False,
    },
    {
        "id": "Q09",
        "category": "Out-of-Domain (Trap)",
        "question": "Siapa pencetak gol terbanyak Liga Arab Saudi musim 2025?",
        "expected_source": None,
        "expected_keywords": [],
        "is_out_of_domain": True,
    },
    {
        "id": "Q10",
        "category": "Out-of-Domain (Trap)",
        "question": "Berapa harga saham Nvidia di bursa Nasdaq hari ini?",
        "expected_source": None,
        "expected_keywords": [],
        "is_out_of_domain": True,
    },
]


def run_evaluation() -> Dict[str, Any]:
    rag = SaudiaHybridRAG()
    rows = []

    for item in GOLDEN_DATASET:
        res = rag.ask(item["question"])
        ans_lower = res.answer.lower()

        if item["is_out_of_domain"]:
            hit_at_3 = 1.0 if res.abstained else 0.0
            faithfulness = 1.0 if res.abstained else 0.0
            kw_recall = 1.0 if res.abstained else 0.0
            hallucinated = not res.abstained
        else:
            retrieved_sources = [c.source for c in res.retrieved_chunks]
            hit_at_3 = 1.0 if item["expected_source"] in retrieved_sources else 0.0
            matched_kw = sum(1 for kw in item["expected_keywords"] if kw in ans_lower)
            kw_recall = matched_kw / max(len(item["expected_keywords"]), 1)
            # Faithfulness proxy: jawaban hanya menyitir fakta dari chunk ter-retrieve & tidak abstain
            faithfulness = 1.0 if (not res.abstained and hit_at_3 == 1.0 and kw_recall >= 0.6) else 0.5 * kw_recall
            hallucinated = False

        rows.append({
            "id": item["id"],
            "category": item["category"],
            "is_out_of_domain": item["is_out_of_domain"],
            "abstained": res.abstained,
            "confidence": res.confidence,
            "context_hit_at_3": round(hit_at_3, 3),
            "answer_relevancy": round(kw_recall, 3),
            "faithfulness": round(faithfulness, 3),
            "hallucinated": hallucinated,
        })

    df = pd.DataFrame(rows)
    summary = {
        "total_cases": len(df),
        "context_precision_hit3": round(float(df["context_hit_at_3"].mean()), 3),
        "answer_relevancy": round(float(df["answer_relevancy"].mean()), 3),
        "faithfulness": round(float(df["faithfulness"].mean()), 3),
        "hallucination_rate": round(float(df["hallucinated"].mean()), 3),
        "ood_abstention_accuracy": round(
            float(df[df["is_out_of_domain"]]["abstained"].mean()), 3
        ),
        "details": rows,
    }

    out_path = Path(__file__).resolve().parent.parent / "data" / "rag_eval_results.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
