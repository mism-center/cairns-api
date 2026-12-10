from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

import pytest

import biomodels_fetch


@pytest.fixture
def flaky_biomodels(monkeypatch):
    """A BioModels search endpoint that fails once with 503, then serves one page of ids."""
    requests_seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests_seen.append(self.path)
            if len(requests_seen) == 1:
                self.send_response(503)
                self.end_headers()
                return
            body = json.dumps({"models": [{"id": "BIOMD0000000001"}, {"id": "MODEL2204280001"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(biomodels_fetch, "BIOMODELS_BASE", f"http://127.0.0.1:{server.server_port}")
    yield requests_seen
    server.shutdown()


def test_listing_retries_transient_server_errors(flaky_biomodels):
    assert biomodels_fetch.search_model_ids("*", 0) == ["BIOMD0000000001", "MODEL2204280001"]
    assert len(flaky_biomodels) == 2


@pytest.fixture
def biomodels_server(monkeypatch):
    """A BioModels server listing every id in `models`, which maps id -> (status, JSON body)."""
    models: dict[str, tuple[int, dict]] = {}
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path.lstrip("/")
            hits.append(path)
            if path == "search":
                status, payload = 200, {"models": [{"id": mid} for mid in models]}
            else:
                status, payload = models[path]
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(biomodels_fetch, "BIOMODELS_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(biomodels_fetch._RETRY, "backoff_factor", 0)
    yield models, hits
    server.shutdown()


def _curated(model_id: str) -> tuple[int, dict]:
    return 200, {"name": f"Model {model_id}", "curationStatus": "CURATED", "format": {"name": "SBML"}}


def _run(output) -> None:
    biomodels_fetch.main(["--output", str(output), "--limit", "0", "--sleep", "0"])


def test_failed_model_fetch_exits_nonzero_and_keeps_previous_output(biomodels_server, tmp_path, capsys):
    models, hits = biomodels_server
    models.update({"BIOMD1": _curated("BIOMD1"), "BIOMD2": (500, {}), "BIOMD3": _curated("BIOMD3")})
    out = tmp_path / "biomodels.json"
    out.write_text("previous", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        _run(out)

    assert exit_info.value.code not in (0, None)
    assert out.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [out]
    assert hits.count("BIOMD2") == 1 + biomodels_fetch._RETRY.total
    assert "BIOMD3" in hits
    assert "BIOMD2" in capsys.readouterr().err


def test_missing_and_unreleased_models_are_skipped(biomodels_server, tmp_path):
    models, hits = biomodels_server
    models.update({
        "BIOMD1": _curated("BIOMD1"),
        "BIOMD2": (404, {"errorMessage": "not found"}),
        "MODEL3": (200, {"name": "Unreleased stub"}),
    })
    out = tmp_path / "biomodels.json"

    _run(out)

    assert [r["identifier"] for r in json.loads(out.read_text(encoding="utf-8"))] == ["BIOMD1"]
    assert hits.count("BIOMD2") == 1


def test_complete_fetch_replaces_output_atomically(biomodels_server, tmp_path, monkeypatch):
    models, _ = biomodels_server
    models.update({mid: _curated(mid) for mid in ("BIOMD1", "BIOMD2", "BIOMD3")})
    out = tmp_path / "biomodels.json"
    out.write_text("previous", encoding="utf-8")
    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaced.append((str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(biomodels_fetch.os, "replace", spy_replace)

    _run(out)

    records = json.loads(out.read_text(encoding="utf-8"))
    assert [r["identifier"] for r in records] == ["BIOMD1", "BIOMD2", "BIOMD3"]
    assert all(r["source"] == "biomodels" for r in records)
    [(src, dst)] = replaced
    assert dst == str(out) and os.path.dirname(src) == str(tmp_path)
    assert list(tmp_path.iterdir()) == [out]


def test_outage_stops_after_consecutive_failures(biomodels_server, tmp_path, capsys):
    models, hits = biomodels_server
    ids = [f"BIOMD{i}" for i in range(biomodels_fetch.MAX_CONSECUTIVE_FAILURES + 5)]
    models.update({mid: (500, {}) for mid in ids})
    out = tmp_path / "biomodels.json"
    out.write_text("previous", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        _run(out)

    assert exit_info.value.code not in (0, None)
    assert out.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [out]
    attempted = [mid for mid in ids if mid in hits]
    assert attempted == ids[: biomodels_fetch.MAX_CONSECUTIVE_FAILURES]
    assert "unavailable" in capsys.readouterr().err
