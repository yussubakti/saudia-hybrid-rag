"""
Generator Dataset Operasional Penerbangan Sintetis (Rute Indonesia <-> Arab Saudi)
untuk proyek Big Data Analytics: Saudia Airlines Hybrid RAG.

CATATAN ETIKA & PRIVASI (bdv14a):
100% data sintetis berbasis pola operasional realistis (musim puncak Ramadhan, Haji,
cuaca pasir/sandstorm, kepadatan slot JED/MED). Tidak menggunakan data internal rahasia.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd


ROUTES = [
    ("CGK", "JED", "SV817", 570, "Boeing 777-300ER"),
    ("CGK", "JED", "SV819", 575, "Boeing 777-300ER"),
    ("CGK", "MED", "SV821", 565, "Boeing 787-10"),
    ("SUB", "JED", "SV823", 585, "Boeing 777-300ER"),
    ("SUB", "MED", "SV825", 580, "Boeing 787-9"),
    ("KNO", "JED", "SV827", 510, "Airbus A330-300"),
    ("UPG", "JED", "SV829", 620, "Boeing 777-300ER"),
    ("JED", "CGK", "SV816", 550, "Boeing 777-300ER"),
    ("MED", "CGK", "SV820", 545, "Boeing 787-10"),
    ("JED", "SUB", "SV822", 565, "Boeing 777-300ER"),
    ("JED", "KNO", "SV826", 495, "Airbus A330-300"),
    ("JED", "RUH", "SV1022", 105, "Airbus A321neo"),
]

AIRPORT_COORDS = {
    "CGK": (-6.1256, 106.6559),
    "SUB": (-7.3798, 112.7868),
    "KNO": (3.6422, 98.8853),
    "UPG": (-5.0616, 119.5540),
    "JED": (21.6796, 39.1565),
    "MED": (24.5534, 39.7051),
    "RUH": (24.9576, 46.6988),
}

DELAY_REASONS = [
    "On-Time",
    "Airport Congestion (Peak Umrah/Hajj)",
    "Late Inbound Aircraft",
    "Weather / Sandstorm",
    "Technical / Maintenance Check",
    "Baggage & Zamzam Loading Delay",
    "ATC Slot Restriction",
]


def classify_gaca_tier(delay_min: float, cancelled: bool) -> str:
    if cancelled:
        return "Cancelled (Refund + up to 150-200% Comp)"
    if delay_min >= 360:
        return "GACA >6h (150 SDR + Hotel + Meals)"
    if delay_min >= 180:
        return "GACA 3-6h (50 SDR + Meals)"
    if delay_min >= 60:
        return "GACA 1-3h (Refreshments)"
    return "On-Time / Minor (<60m)"


def generate_dataset(n_rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Rentang 2 tahun penuh (2024-01-01 s.d. 2025-12-31)
    start_ts = pd.Timestamp("2024-01-01")
    end_ts = pd.Timestamp("2025-12-31")
    total_days = (end_ts - start_ts).days

    day_offsets = rng.integers(0, total_days + 1, size=n_rows)
    dates = start_ts + pd.to_timedelta(day_offsets, unit="D")
    hours = rng.choice([1, 3, 7, 10, 14, 17, 19, 22, 23], size=n_rows, p=[0.14, 0.10, 0.08, 0.08, 0.10, 0.12, 0.14, 0.14, 0.10])
    scheduled_dep = dates + pd.to_timedelta(hours, unit="h")

    route_idx = rng.integers(0, len(ROUTES), size=n_rows)
    origins = [ROUTES[i][0] for i in route_idx]
    dests = [ROUTES[i][1] for i in route_idx]
    flight_nos = [ROUTES[i][2] for i in route_idx]
    sched_dur = np.array([ROUTES[i][3] for i in route_idx])
    aircrafts = [ROUTES[i][4] for i in route_idx]

    months = scheduled_dep.month.to_numpy()
    # Musim puncak Umrah Ramadhan (Mar-Apr) & Haji (Mei-Jun) serta akhir tahun (Des)
    is_peak_season = np.isin(months, [3, 4, 5, 6, 12])

    # Baseline delay eksponensial (mayoritas on-time / minor)
    base_delay = rng.exponential(scale=18.0, size=n_rows) - 8.0
    base_delay = np.clip(base_delay, 0.0, None)

    # Tambahan delay saat peak season & jam malam padat
    peak_add = np.where(is_peak_season, rng.gamma(shape=2.0, scale=18.0, size=n_rows), 0.0)
    night_add = np.where(np.isin(hours, [19, 22, 23, 1]), rng.uniform(0, 15, size=n_rows), 0.0)

    # Rute JED/SUB/UPG punya variansi sedikit lebih tinggi saat puncak Umrah/Haji
    route_add = np.where(np.array(dests) == "JED", rng.uniform(0, 12, size=n_rows), 0.0)

    delay_minutes = base_delay + peak_add + night_add + route_add

    # Inject ~2.2% anomali ekstrem (sandstorm, technical AOG, slot disruption > 180-540 menit)
    anomaly_mask = rng.random(size=n_rows) < 0.022
    delay_minutes = np.where(
        anomaly_mask,
        delay_minutes + rng.uniform(180.0, 480.0, size=n_rows),
        delay_minutes,
    )
    delay_minutes = np.round(delay_minutes, 1)

    # ~0.4% pembatalan
    cancelled = (delay_minutes > 460) & (rng.random(size=n_rows) < 0.35)

    # Load factor & jumlah jamaah/penumpang + galon Zamzam (khusus rute pulang dari JED/MED)
    capacity = np.where(np.array(aircrafts) == "Boeing 777-300ER", 380,
               np.where(np.array(aircrafts) == "Boeing 787-10", 357,
               np.where(np.array(aircrafts) == "Airbus A321neo", 188, 298)))
    load_factor = np.clip(
        rng.normal(loc=0.84, scale=0.07, size=n_rows) + np.where(is_peak_season, 0.09, 0.0),
        0.52,
        0.99,
    )
    passengers = np.round(capacity * load_factor).astype(int)
    is_return_from_ksa = np.isin(origins, ["JED", "MED"])
    zamzam_gallons = np.where(
        is_return_from_ksa,
        np.round(passengers * rng.uniform(0.72, 0.94, size=n_rows)).astype(int),
        0,
    )

    # Penyebab delay
    reasons = []
    for d, is_pk, is_ret, is_anom in zip(delay_minutes, is_peak_season, is_return_from_ksa, anomaly_mask):
        if d < 30:
            reasons.append("On-Time")
        elif is_anom:
            reasons.append(rng.choice(["Weather / Sandstorm", "Technical / Maintenance Check", "ATC Slot Restriction"], p=[0.4, 0.4, 0.2]))
        elif is_ret and rng.random() < 0.35:
            reasons.append("Baggage & Zamzam Loading Delay")
        elif is_pk and rng.random() < 0.55:
            reasons.append("Airport Congestion (Peak Umrah/Hajj)")
        else:
            reasons.append(rng.choice(["Late Inbound Aircraft", "ATC Slot Restriction", "Airport Congestion (Peak Umrah/Hajj)"]))

    df = pd.DataFrame({
        "flight_id": [f"FLT-{i+1:06d}" for i in range(n_rows)],
        "flight_number": flight_nos,
        "scheduled_departure": scheduled_dep,
        "year": scheduled_dep.year,
        "month": scheduled_dep.month,
        "day_of_week": scheduled_dep.day_name(),
        "departure_hour": hours,
        "origin": origins,
        "destination": dests,
        "route": [f"{o}-{d}" for o, d in zip(origins, dests)],
        "aircraft_type": aircrafts,
        "scheduled_duration_min": sched_dur,
        "delay_minutes": delay_minutes,
        "is_delayed_30m": delay_minutes >= 30,
        "is_delayed_180m": delay_minutes >= 180,
        "is_cancelled": cancelled,
        "is_peak_season": is_peak_season,
        "passengers": passengers,
        "load_factor": np.round(load_factor, 3),
        "zamzam_gallons": zamzam_gallons,
        "delay_reason": reasons,
        "gaca_tier": [classify_gaca_tier(d, c) for d, c in zip(delay_minutes, cancelled)],
        "origin_lat": [AIRPORT_COORDS[o][0] for o in origins],
        "origin_lon": [AIRPORT_COORDS[o][1] for o in origins],
        "dest_lat": [AIRPORT_COORDS[d][0] for d in dests],
        "dest_lon": [AIRPORT_COORDS[d][1] for d in dests],
    })

    return df.sort_values("scheduled_departure").reset_index(drop=True)


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    out_parquet = out_dir / "saudia_id_sa_flights.parquet"
    out_csv = out_dir / "saudia_id_sa_flights_sample.csv"

    df = generate_dataset(n_rows=12000, seed=42)
    df.to_parquet(out_parquet, index=False)
    df.head(200).to_csv(out_csv, index=False)

    print(f"Generated {len(df):,} flight records -> {out_parquet}")
    print(f"Delay >= 180m (GACA Comp Eligible): {df['is_delayed_180m'].sum():,} ({df['is_delayed_180m'].mean()*100:.2f}%)")
    print(f"Peak season avg delay: {df[df['is_peak_season']]['delay_minutes'].mean():.1f} min vs Off-peak: {df[~df['is_peak_season']]['delay_minutes'].mean():.1f} min")
