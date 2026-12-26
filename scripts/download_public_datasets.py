"""Download and verify metadata for publicly accessible DermaFair AI datasets.

Respects all dataset licenses and never bypasses authentication or terms of use.
For datasets hosted on Kaggle/Mendeley/external archives requiring manual download,
prints the official URL and verification checklist.
"""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

RAW_DIR = Path("datasets/raw")
REGISTRY_PATH = Path("data/dataset_registry.csv")

# Official public endpoints that do not require auth or bypassing access gates
PUBLIC_ENDPOINTS = {
    "isic_archive": "https://api.isic-archive.com/api/v2/images/?limit=10",
    "ham10000": "https://api.isic-archive.com/api/v2/collections/212/",
    "bcn20000": "https://api.isic-archive.com/api/v2/collections/249/",
    "fitzpatrick17k": "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv",
    "pad_ufes_20": "https://data.mendeley.com/datasets/zr7vgbcyr2/1",
}


def check_url(url: str, timeout: int = 10) -> dict:
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported URL scheme: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            return {"reachable": True, "status": resp.status, "content_type": resp.headers.get("Content-Type", "")}
    except urllib.error.HTTPError as e:
        return {"reachable": False, "status": e.code, "error": str(e)}
    except Exception as e:
        return {"reachable": False, "status": None, "error": str(e)}


def download_isic_sample_metadata(limit: int = 10) -> dict:
    out_dir = RAW_DIR / "isic_archive"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://api.isic-archive.com/api/v2/images/?limit={limit}"
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported URL scheme: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
    with urllib.request.urlopen(req, timeout=15) as resp:  # nosec B310
        data = json.loads(resp.read().decode("utf-8"))
    out_file = out_dir / "sample_metadata.json"
    out_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"saved_to": str(out_file), "count": len(data.get("results", []))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Only check URL reachability")
    parser.add_argument("--fetch-isic-metadata", action="store_true", help="Fetch public ISIC API v2 sample metadata")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}

    for ds_id, url in PUBLIC_ENDPOINTS.items():
        status = check_url(url)
        report[ds_id] = {"url": url, **status}

    if not args.verify_only and args.fetch_isic_metadata and report["isic_archive"]["reachable"]:
        try:
            report["isic_archive"]["download"] = download_isic_sample_metadata(limit=10)
        except Exception as e:
            report["isic_archive"]["download_error"] = str(e)

    # Also document official manual download instructions for full multi-GB datasets
    report["full_download_notes"] = {
        "ham10000": "Download full archive via ISIC Archive collection 212 or Harvard Dataverse (CC-BY-NC-4.0).",
        "isic_archive": "Use ISIC CLI (`isic image download`) with license filtering (CC-0 / CC-BY-NC).",
        "fitzpatrick17k": "Clone https://github.com/mattgroh/fitzpatrick17k and follow README atlas terms.",
        "pad_ufes_20": "Download from Mendeley Data (CC-BY-4.0): https://data.mendeley.com/datasets/zr7vgbcyr2/1",
        "bcn20000": "Download full archive via ISIC Archive collection 249 (CC-BY-NC-4.0).",
    }

    out_report = Path("data/download_verification_report.json")
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
