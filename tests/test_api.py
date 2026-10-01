import pytest
from fastapi.testclient import TestClient

from footfall.api import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        yield client


def test_health_and_static_ui(client):
    assert client.get("/api/health").json()["local_only"]
    assert "Understand the flow" in client.get("/").text


def test_empty_sources_and_runs(client):
    assert client.get("/api/sources").json() == []
    assert client.get("/api/runs").json() == []


def test_disallow_cross_origin_write(client):
    assert client.post("/api/runs", headers={"Origin": "https://evil.example"}, json={}).status_code == 403


def test_host_rebinding_rejected(client):
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 400


def test_unknown_source_cannot_read_paths(client):
    assert client.get("/api/sources/not-a-real-source/video").status_code == 404


def test_invalid_upload_rejected(client):
    assert client.post("/api/upload", files={"file": ("malware.exe", b"fake")}).status_code == 415
    assert client.post("/api/upload", files={"file": ("fake.mp4", b"fake")}).status_code == 422


def test_invalid_geometry_rejected_before_run(client):
    response = client.post("/api/runs", json={"source_id": "x", "config": {"lines": [{"start": [2, 2]}]}})
    assert response.status_code == 422


def test_artifact_allowlist(client, tmp_path):
    path = tmp_path / "runs" / "r1"
    path.mkdir()
    (path / "secret.txt").write_text("hidden")
    assert client.get("/api/runs/r1/files/secret.txt").status_code == 404
