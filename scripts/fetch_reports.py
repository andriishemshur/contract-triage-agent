"""Download the report PDFs listed in data/esg/reports.yaml into data/esg/pdfs/<id>.pdf.

PDFs are never committed; this script plus the pinned sha256 makes the corpus reproducible.
- A file that is already on disk is not downloaded again, only checked.
- sha256: null  -> the hash is printed so you can pin it in reports.yaml.
- sha256 pinned -> a different file is an error (the company replaced the PDF, or a wrong mirror).
- If a site blocks scripts, download the PDF by hand to data/esg/pdfs/<id>.pdf and rerun.

Usage (from the repository root):
    python scripts/fetch_reports.py [--only sap_2025 ...] [--list data/esg/reports.yaml]
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

PDF_DIR = Path("data/esg/pdfs")
USER_AGENT = "Mozilla/5.0 (research script; fetches public annual reports)"


class FetchError(Exception):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(report: dict, pdf_dir: Path = PDF_DIR) -> tuple[Path, str]:
    """Make sure data/esg/pdfs/<id>.pdf exists and matches the pinned hash. Returns (path, sha256)."""
    path = pdf_dir / f"{report['id']}.pdf"
    if not path.exists():
        pdf_dir.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(report["url"], headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
        except OSError as e:  # URLError and HTTPError are OSError subclasses
            raise FetchError(f"{report['id']}: download failed ({e}); put the PDF at {path} by hand") from e
        if not data.startswith(b"%PDF"):
            raise FetchError(f"{report['id']}: {report['url']} did not return a PDF (blocked or an HTML page?)")
        path.write_bytes(data)  # only a verified PDF is written, so a failed run leaves nothing half-done
    digest = sha256(path)
    if report.get("sha256") and report["sha256"] != digest:
        raise FetchError(f"{report['id']}: sha256 mismatch: pinned {report['sha256']}, file {digest}")
    return path, digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", type=Path, default=Path("data/esg/reports.yaml"))
    parser.add_argument("--only", nargs="*", help="report ids to fetch (default: all)")
    args = parser.parse_args()

    reports = yaml.safe_load(args.list.read_text(encoding="utf-8"))["reports"]
    if args.only:
        reports = [r for r in reports if r["id"] in set(args.only)]
    failed = 0
    for report in reports:
        try:
            path, digest = fetch(report)
        except FetchError as e:
            print(f"[FAIL] {e}", file=sys.stderr)
            failed += 1
            continue
        status = "ok" if report.get("sha256") else "NOT PINNED, add to reports.yaml"
        print(f"[{status}] {report['id']}: {path} ({path.stat().st_size / 1e6:.1f} MB)\n    sha256: {digest}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
