"""Smoke tests for FIELDNOTES Flask routes."""

from app import app


def test_html_routes_return_200():
    client = app.test_client()
    routes = [
        ("/", b"FIELDNOTES"),
        ("/mutations", b"Mutation Explorer"),
        ("/functional-analysis", b"Functional Analysis"),
        ("/structure", b"Structure Viewer"),
        ("/evidence", b"Evidence &amp; Literature"),
    ]
    for path, expected in routes:
        resp = client.get(path, headers={"Accept": "text/html"})
        assert resp.status_code == 200
        assert expected in resp.data


def test_status_json_routes():
    client = app.test_client()
    for path in ["/?format=json", "/api/status"]:
        resp = client.get(path)
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["datasets_loaded"] is False
        assert data["models_trained"] is False
