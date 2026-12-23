"""scripts/fetch_reports.py without network: file:// URLs stand in for the company sites."""

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_reports", ROOT / "scripts" / "fetch_reports.py")
fetch_reports = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_reports)


def test_reports_yaml_is_well_formed():
    reports = yaml.safe_load((ROOT / "data" / "esg" / "reports.yaml").read_text(encoding="utf-8"))["reports"]
    ids = [r["id"] for r in reports]
    assert len(ids) == len(set(ids))
    assert all(r["url"].startswith("https://") for r in reports)


def test_fetch_pins_and_verifies_hash(tmp_path):
    src = tmp_path / "remote.pdf"
    src.write_bytes(b"%PDF-1.7 fake")
    report = {"id": "x", "url": src.as_uri(), "sha256": None}

    path, digest = fetch_reports.fetch(report, tmp_path / "pdfs")
    assert path.read_bytes() == b"%PDF-1.7 fake"

    fetch_reports.fetch({**report, "sha256": digest}, tmp_path / "pdfs")  # pinned and equal: ok
    with pytest.raises(fetch_reports.FetchError, match="mismatch"):
        fetch_reports.fetch({**report, "sha256": "0" * 64}, tmp_path / "pdfs")


def test_fetch_rejects_non_pdf(tmp_path):
    src = tmp_path / "blocked.html"
    src.write_bytes(b"<html>403</html>")
    with pytest.raises(fetch_reports.FetchError, match="did not return a PDF"):
        fetch_reports.fetch({"id": "y", "url": src.as_uri(), "sha256": None}, tmp_path / "pdfs")
    assert not (tmp_path / "pdfs" / "y.pdf").exists()
