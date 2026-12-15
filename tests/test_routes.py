"""Integration tests for FIELDNOTES MVP routes and prediction API."""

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
        assert data["datasets_loaded"] is True
        assert data["models_trained"] is True
        assert data["status"] == "mvp_active"


def test_api_predict_valid_and_invalid():
    client = app.test_client()

    ok_resp = client.post("/api/predict", json={"mutation": "Y220C"})
    assert ok_resp.status_code == 200
    payload = ok_resp.get_json()
    assert payload["input_aa_change"] == "Y220C"
    assert payload["parsed"]["position"] == 220
    assert payload["parsed"]["domain"] == "DBD"
    assert payload["predicted_class"] in {
        "Functional",
        "Partially functional",
        "Non-functional",
        "Supertrans",
    }
    assert len(payload["class_scores"]) == 4
    assert "score_note" in payload
    assert payload["nci_reference"]["observed_nci_class"] == "Non-functional"

    for bad in ["E2X", "R175R", "K132fs", "Y500C", ""]:
        bad_resp = client.post("/api/predict", json={"mutation": bad})
        assert bad_resp.status_code == 400
        assert "error" in bad_resp.get_json()


def test_functional_analysis_and_mutations_workflows():
    client = app.test_client()

    post_ok = client.post("/functional-analysis", data={"mutation": "V147L"})
    assert post_ok.status_code == 200
    assert b"V147L" in post_ok.data
    assert b"Model Output Scores" in post_ok.data

    post_bad = client.post("/functional-analysis", data={"mutation": "E2X"})
    assert post_bad.status_code == 200
    assert b"Invalid Mutation Input" in post_bad.data

    mut_search = client.get("/mutations?q=V147L")
    assert mut_search.status_code == 200
    assert b"V147L" in mut_search.data
