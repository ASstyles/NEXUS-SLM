"""Cross-platform deterministic canonical hashing and Unicode/newline normalization utilities."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


def normalize_unicode_nfc(obj: Any) -> Any:
    """Recursively normalize all strings in a JSON-compatible object to Unicode NFC."""
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, list):
        return [normalize_unicode_nfc(item) for item in obj]
    if isinstance(obj, dict):
        return {
            unicodedata.normalize("NFC", str(k)): normalize_unicode_nfc(v)
            for k, v in obj.items()
        }
    return obj


def normalize_text_for_dedup(text: str) -> str:
    """Deterministic cross-platform text normalization for duplicate and conflict detection.

    Preserves Devanagari script and word tokens while normalizing:
    - Unicode NFC composition (prevents macOS NFD vs Windows/Linux NFC drift)
    - Zero-width invisible characters stripped
    - Lowercasing and punctuation/whitespace normalization
    """
    nfc = unicodedata.normalize("NFC", text or "")
    cleaned = nfc.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    lowered = cleaned.lower().strip()
    stripped = re.sub(r"[^\w\u0900-\u097f\s]", " ", lowered)
    return re.sub(r"\s+", " ", stripped).strip()


def extract_template_skeleton(text: str) -> str:
    """Map surface slot-filled variants and minor perturbations to canonical template skeleton."""
    t = unicodedata.normalize("NFC", text or "").replace("\u200b", "").replace("\ufeff", "").lower().strip()
    t = re.sub(r"\b(?:ord|inv|awb|trk|txn)[-_]?\d+\b|\#\d+\b", "<ORDER_ID>", t)
    t = re.sub(r"[\$₹]\s*\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s*(?:rupees|rs|inr|usd)\b", "<AMOUNT>", t)
    t = re.sub(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", "<EMAIL>", t)
    t = re.sub(r"https?://\S+|www\.\S+", "<URL>", t)
    t = re.sub(r"\b\d{10,12}\b", "<PHONE>", t)
    t = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "<DATE>", t)
    cities = (
        "mumbai|delhi|bangalore|bengaluru|hyderabad|chennai|kolkata|pune|"
        "ahmedabad|jaipur|surat|lucknow|kanpur|nagpur|indore|bhopal|patna|"
        "vadodara|ghaziabad|ludhiana|agra|nashik|varanasi|chandigarh"
    )
    t = re.sub(rf"\b({cities})\b", "<CITY>", t)
    gateways = "paytm|google pay|phonepe|razorpay|hdfc netbanking|sbi upi|icici bank|cred"
    t = re.sub(rf"\b({gateways})\b", "<GATEWAY>", t)
    t = re.sub(r"\b\d+\b", "<NUM>", t)
    # Normalize common noisy trailing punctuation & slang prefixes from V2 synthesizer
    t = re.sub(r"^(?:arrey bhai|sir please|yaar|hello team,)\s+", "", t)
    # Collapse repeated punctuation to normalize surface noise
    t = re.sub(r"[!?.,]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def sha256_raw(path: Path) -> str:
    """Compute SHA-256 over raw file bytes on disk (OS line-ending sensitive)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical_lf(path: Path) -> str:
    """Compute SHA-256 after normalizing CRLF line endings to LF."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def canonical_logical_bytes_jsonl(path: Path) -> bytes:
    """Serialize JSONL rows deterministically (NFC strings, sorted keys, UTF-8, LF).

    Produces identical bytes across Windows, Linux, and macOS regardless of
    line endings, JSON key ordering, ASCII escaping, or Unicode composition form.
    """
    raw_text = path.read_text(encoding="utf-8")
    out_lines = []
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        obj = normalize_unicode_nfc(json.loads(line))
        out_lines.append(
            json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
    if not out_lines:
        return b""
    return ("\n".join(out_lines) + "\n").encode("utf-8")


def canonical_logical_bytes_json(path: Path) -> bytes:
    """Serialize JSON document deterministically (NFC strings, sorted keys, UTF-8, LF)."""
    obj = normalize_unicode_nfc(json.loads(path.read_text(encoding="utf-8")))
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def sha256_canonical_logical(path: Path) -> str:
    """Compute cross-platform logical-content SHA-256 for JSONL, JSON, UTF-8 text, or raw binary files."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return hashlib.sha256(canonical_logical_bytes_jsonl(path)).hexdigest()
    if suffix == ".json":
        return hashlib.sha256(canonical_logical_bytes_json(path)).hexdigest()
    if suffix in {".pt", ".pth", ".bin", ".safetensors", ".onnx", ".gguf", ".joblib", ".pkl", ".png", ".jpg", ".pyc"}:
        return sha256_raw(path)
    try:
        text_nfc = unicodedata.normalize("NFC", path.read_text(encoding="utf-8")).replace("\r\n", "\n")
    except UnicodeDecodeError:
        return sha256_raw(path)
    return hashlib.sha256(text_nfc.encode("utf-8")).hexdigest()


def compute_all_hashes(path: Path) -> dict[str, str]:
    """Return raw, canonical_lf, and canonical_logical SHA-256 digests for a file."""
    return {
        "raw_sha256": sha256_raw(path),
        "canonical_lf_sha256": sha256_canonical_lf(path),
        "canonical_logical_sha256": sha256_canonical_logical(path),
    }
