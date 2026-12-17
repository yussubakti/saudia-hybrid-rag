"""
Modul Data Governance & Privacy: PII Masking & Anonymization (Materi bdv14a).

Melindungi data pribadi penumpang (PNR, nomor paspor, NIK, email, telepon, nomor tiket)
sebelum masuk ke vector database maupun dikirim ke eksternal LLM (selaras UU PDP & GACA).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


PII_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    ("PHONE", re.compile(r"(?:\+62|\+966|08)\d{8,13}\b"), "[PHONE_REDACTED]"),
    ("NIK_ID", re.compile(r"\b\d{16}\b"), "[NIK_REDACTED]"),
    ("TICKET_13", re.compile(r"\b065[-\s]?\d{10}\b"), "[SAUDIA_ETICKET_REDACTED]"),  # 065 = Saudia IATA prefix
    ("PASSPORT", re.compile(r"\b[A-Z]{1,2}\d{7,8}\b"), "[PASSPORT_REDACTED]"),
    ("PNR_CODE", re.compile(r"(?i)\b(?:PNR|booking\s*(?:code|ref(?:erence)?))[:\s#-]*([A-Z0-9]{6})\b"), "PNR: [PNR_REDACTED]"),
]


@dataclass
class MaskingReport:
    masked_text: str
    redactions: Dict[str, int] = field(default_factory=dict)

    @property
    def total_redacted(self) -> int:
        return sum(self.redactions.values())


def mask_pii(text: str) -> MaskingReport:
    """Mendeteksi dan menyamarkan seluruh pola PII pada teks."""
    redactions: Dict[str, int] = {}
    cleaned = text
    for label, pattern, replacement in PII_PATTERNS:
        cleaned, count = pattern.subn(replacement, cleaned)
        if count > 0:
            redactions[label] = count
    return MaskingReport(masked_text=cleaned, redactions=redactions)


if __name__ == "__main__":
    sample = (
        "Halo CS Saudia, saya Budi (email: budi.santoso@gmail.com, HP +6281234567890). "
        "Paspor saya C1234567, NIK 3275011205900001, tiket 065-1234567890, PNR: SV9X2K. "
        "Penerbangan CGK-JED saya delay 4 jam, apa hak kompensasi saya?"
    )
    rep = mask_pii(sample)
    print("Original :", sample)
    print("Masked   :", rep.masked_text)
    print("Redacted :", rep.redactions)
