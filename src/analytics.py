"""
Modul Analitik Big Data Penerbangan Saudia Airlines Rute Indonesia <-> Arab Saudi:
- Query SQL cepat di atas Apache Parquet dengan DuckDB (bdv02/bdv05)
- Analisis Time-Series pola keterlambatan musiman (bdv08a)
- Deteksi Anomali Delay Ekstrem dengan Isolation Forest (bdv08b)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


DEFAULT_PARQUET = Path(__file__).resolve().parent.parent / "data" / "saudia_id_sa_flights.parquet"


class FlightAnalyticsEngine:
    def __init__(self, parquet_path: Path | str = DEFAULT_PARQUET):
        self.parquet_path = Path(parquet_path)
        if not self.parquet_path.exists():
            raise FileNotFoundError(
                f"Dataset Parquet tidak ditemukan di {self.parquet_path}. "
                "Jalankan data/generate_synthetic_flights.py terlebih dahulu."
            )
        self.con = duckdb.connect(database=":memory:")
        self.df = pd.read_parquet(self.parquet_path)
        self.con.register("flights", self.df)

    def get_kpi_summary(self) -> Dict[str, Any]:
        q = """
        SELECT
            COUNT(*) AS total_flights,
            ROUND(AVG(delay_minutes), 1) AS avg_delay_min,
            ROUND(100.0 * AVG(CASE WHEN delay_minutes < 30 THEN 1 ELSE 0 END), 1) AS otp_pct,
            SUM(CASE WHEN delay_minutes >= 180 THEN 1 ELSE 0 END) AS gaca_comp_flights,
            ROUND(100.0 * AVG(CASE WHEN delay_minutes >= 180 THEN 1 ELSE 0 END), 2) AS gaca_comp_pct,
            SUM(passengers) AS total_passengers,
            SUM(zamzam_gallons) AS total_zamzam_gallons
        FROM flights
        """
        row = self.con.execute(q).fetchdf().iloc[0].to_dict()
        return row

    def get_route_summary(self) -> pd.DataFrame:
        q = """
        SELECT
            route,
            COUNT(*) AS flights,
            ROUND(AVG(delay_minutes), 1) AS avg_delay_min,
            ROUND(QUANTILE_CONT(delay_minutes, 0.95), 1) AS p95_delay_min,
            ROUND(100.0 * AVG(CASE WHEN delay_minutes >= 180 THEN 1 ELSE 0 END), 2) AS gaca_3h_pct,
            SUM(zamzam_gallons) AS total_zamzam
        FROM flights
        GROUP BY route
        ORDER BY avg_delay_min DESC
        """
        return self.con.execute(q).fetchdf()

    def get_monthly_timeseries(self) -> pd.DataFrame:
        q = """
        SELECT
            STRFTIME(scheduled_departure, '%Y-%m') AS year_month,
            COUNT(*) AS flights,
            ROUND(AVG(delay_minutes), 1) AS avg_delay_min,
            SUM(CASE WHEN delay_minutes >= 180 THEN 1 ELSE 0 END) AS gaca_comp_events,
            MAX(CASE WHEN is_peak_season THEN 1 ELSE 0 END) AS is_peak_season
        FROM flights
        GROUP BY 1
        ORDER BY 1
        """
        return self.con.execute(q).fetchdf()

    def get_delay_reasons(self) -> pd.DataFrame:
        q = """
        SELECT
            delay_reason,
            COUNT(*) AS total_flights,
            ROUND(AVG(delay_minutes), 1) AS avg_delay_min
        FROM flights
        WHERE delay_minutes >= 30
        GROUP BY delay_reason
        ORDER BY total_flights DESC
        """
        return self.con.execute(q).fetchdf()

    def detect_anomalies_isolation_forest(self, contamination: float = 0.025) -> pd.DataFrame:
        """Deteksi penerbangan anomali (delay ekstrem + load factor tinggi + jam sibuk)."""
        features = self.df[["delay_minutes", "departure_hour", "load_factor", "zamzam_gallons"]].copy()
        iso = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        preds = iso.fit_predict(features)
        scores = iso.decision_function(features)

        result = self.df.copy()
        result["anomaly_flag"] = preds == -1
        result["anomaly_score"] = np.round(-scores, 4)
        return result

    def answer_structured_context(self, query: str) -> str:
        """
        Menyusun ringkasan konteks analitik terstruktur (Hybrid RAG Structured Retrieval)
        berdasarkan kata kunci rute/delay/musim pada pertanyaan user.
        """
        q_lower = query.lower()
        kpi = self.get_kpi_summary()
        routes = self.get_route_summary()

        lines = [
            "=== KONTEKS DATA OPERASIONAL PENERBANGAN SAUDIA (ID <-> SA, 2024-2025, N=12.000) ===",
            f"- Total penerbangan dianalisis: {int(kpi['total_flights']):,} | On-Time Performance (<30m): {kpi['otp_pct']}% | Rata-rata delay: {kpi['avg_delay_min']} menit.",
            f"- Penerbangan delay >= 3 jam (memenuhi ambang kompensasi GACA 50/150 SDR): {int(kpi['gaca_comp_flights']):,} ({kpi['gaca_comp_pct']}%).",
            f"- Total galon Air Zamzam 5L ditangani pada rute kepulangan (JED/MED -> ID): {int(kpi['total_zamzam_gallons']):,} galon.",
        ]

        # Cek apakah user menyebut rute spesifik
        matched_routes = []
        for r in routes["route"]:
            orig, dest = r.split("-")
            if r.lower() in q_lower or (orig.lower() in q_lower and dest.lower() in q_lower):
                matched_routes.append(r)

        if matched_routes:
            sub = routes[routes["route"].isin(matched_routes)]
            lines.append("- Statistik rute spesifik yang ditanyakan:")
            for _, row in sub.iterrows():
                lines.append(
                    f"  * {row['route']}: {int(row['flights'])} penerbangan, rata-rata delay {row['avg_delay_min']} menit, "
                    f"P95 delay {row['p95_delay_min']} menit, proporsi delay >=3 jam: {row['gaca_3h_pct']}%."
                )
        else:
            top3 = routes.head(3)
            lines.append("- Top 3 rute dengan rata-rata delay tertinggi:")
            for _, row in top3.iterrows():
                lines.append(
                    f"  * {row['route']}: rata-rata {row['avg_delay_min']} menit (P95: {row['p95_delay_min']} menit, delay >=3 jam: {row['gaca_3h_pct']}%)."
                )

        reasons = self.get_delay_reasons().head(3)
        reason_str = ", ".join(f"{r['delay_reason']} ({int(r['total_flights'])}x)" for _, r in reasons.iterrows())
        lines.append(f"- Top 3 penyebab delay (>=30m): {reason_str}.")
        return "\n".join(lines)


if __name__ == "__main__":
    eng = FlightAnalyticsEngine()
    print(eng.answer_structured_context("Rute CGK-JED paling sering delay kapan?"))
    anom_df = eng.detect_anomalies_isolation_forest()
    print("Anomali terdeteksi:", int(anom_df["anomaly_flag"].sum()))
