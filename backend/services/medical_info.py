"""Phase 3.2: Free Medical Knowledge Lookup (NIH MedlinePlus -> PubMed E-utilities -> Wikipedia REST)
with 24-hour SQLite cache keyed by normalized disease name (<5 ms cached response).
"""

import json
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

CACHE_DB_PATH = Path("data/medical_info_cache.db")
CACHE_TTL_SECONDS = 86400  # 24 hours


def _init_cache(db_path: Path = CACHE_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS medical_cache (
            disease_key TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            cached_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _fetch_medlineplus_summary(disease: str) -> dict | None:
    """Query NIH MedlinePlus Health Topics Web Service for patient-facing summaries."""
    import re
    import xml.etree.ElementTree as ET

    q = urllib.parse.quote(disease)
    url = f"https://wsearch.nlm.nih.gov/ws/query?db=healthTopics&term={q}&retmax=1"
    req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.2"})
    with urllib.request.urlopen(req, timeout=5) as r:  # nosec B310
        xml_bytes = r.read()
    root = ET.fromstring(xml_bytes)  # nosec B314
    doc = root.find(".//document")
    if doc is None:
        return None
    page_url = doc.attrib.get("url", f"https://medlineplus.gov/search/?query={q}")
    summary_raw = ""
    for c in doc.findall("content"):
        if c.attrib.get("name") == "FullSummary" and c.text:
            summary_raw = c.text
            break
    if not summary_raw:
        return None
    summary_clean = re.sub(r"<[^>]+>", " ", summary_raw)
    summary_clean = re.sub(r"\s+", " ", summary_clean).strip()
    return {
        "disease": disease,
        "summary": summary_clean[:500],
        "when_to_see_doctor": "Consult a board-certified dermatologist for persistent, spreading, bleeding, or painful skin lesions.",
        "source": "NIH MedlinePlus Health Topics",
        "source_url": page_url,
    }


def _fetch_pubmed_summary(disease: str) -> dict | None:
    q = urllib.parse.quote(f"{disease}[Title/Abstract] dermatology")
    esearch = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={q}&retmax=1&retmode=json"
    req = urllib.request.Request(esearch, headers={"User-Agent": "DermaFair-AI-Research/0.2"})
    with urllib.request.urlopen(req, timeout=4) as r:  # nosec B310
        data = json.loads(r.read().decode("utf-8"))
    ids = data.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return None
    pmid = ids[0]
    esum = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={pmid}&retmode=json"
    with urllib.request.urlopen(urllib.request.Request(esum, headers={"User-Agent": "DermaFair-AI-Research/0.2"}), timeout=4) as r2:  # nosec B310
        sdata = json.loads(r2.read().decode("utf-8"))
    doc = sdata.get("result", {}).get(pmid, {})
    title = doc.get("title", f"{disease} dermatology literature")
    return {
        "disease": disease,
        "summary": f"PubMed PMID {pmid}: {title}",
        "when_to_see_doctor": "Consult a board-certified dermatologist for persistent, spreading, bleeding, or painful skin lesions.",
        "source": "NIH PubMed E-utilities",
        "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    }


def _fetch_wikipedia_summary(disease: str) -> dict | None:
    slug = urllib.parse.quote(disease.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.2"})
    with urllib.request.urlopen(req, timeout=4) as r:  # nosec B310
        data = json.loads(r.read().decode("utf-8"))
    extract = data.get("extract")
    if not extract:
        return None
    return {
        "disease": disease,
        "summary": extract[:450],
        "when_to_see_doctor": "Seek medical evaluation if the lesion changes in size, shape, or color, or fails to heal.",
        "source": "Wikipedia REST Summary",
        "source_url": data.get("content_urls", {}).get("desktop", {}).get("page", f"https://en.wikipedia.org/wiki/{slug}"),
    }


def lookup_medical_info(disease: str, db_path: Path = CACHE_DB_PATH, allow_network: bool = True) -> dict:
    """Return cached NIH/PubMed/Wikipedia educational summary (<5 ms when cached)."""
    key = f"v2:{disease.strip().lower()}"
    conn = _init_cache(db_path)
    try:
        row = conn.execute("SELECT payload_json, cached_at FROM medical_cache WHERE disease_key = ?", (key,)).fetchone()
        if row and (time.time() - float(row[1])) < CACHE_TTL_SECONDS:
            return json.loads(row[0])

        result = None
        if allow_network:
            for fetcher in (_fetch_medlineplus_summary, _fetch_wikipedia_summary, _fetch_pubmed_summary):
                try:
                    result = fetcher(disease)
                    if result:
                        break
                except Exception as exc:
                    _ = exc
                    continue

        if not result:
            medline_q = urllib.parse.quote(disease)
            result = {
                "disease": disease,
                "summary": f"Educational reference lookup for {disease}. See NIH MedlinePlus for patient-facing clinical guidance.",
                "when_to_see_doctor": "Consult a qualified dermatologist for an in-person exam, dermoscopy, or biopsy.",
                "source": "NIH MedlinePlus Search",
                "source_url": f"https://medlineplus.gov/search/?query={medline_q}",
            }

        conn.execute(
            "INSERT OR REPLACE INTO medical_cache (disease_key, payload_json, cached_at) VALUES (?, ?, ?)",
            (key, json.dumps(result), time.time()),
        )
        conn.commit()
        return result
    finally:
        conn.close()
