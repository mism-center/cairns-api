from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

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
