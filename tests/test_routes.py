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
    assert b"Selected Variant Detail" in mut_search.data
    assert b"Inspect Residue 147 Structure" in mut_search.data
    assert b"/evidence?q=V147L" in mut_search.data


def test_mutation_explorer_search_filter_pagination_and_validation():
    client = app.test_client()

    # Search by residue position
    pos_resp = client.get("/mutations?q=220")
    assert pos_resp.status_code == 200
    assert b"Y220C" in pos_resp.data
    assert b"Page 1 of" in pos_resp.data

    # Filter by functional class and domain
    filt_resp = client.get("/mutations?domain=DBD&label_filter=Non-functional&page=2")
    assert filt_resp.status_code == 200
    assert b"Page 2 of" in filt_resp.data
    assert b"Labelled" in filt_resp.data

    # Filter unlabelled clearly separated
    unlab_resp = client.get("/mutations?label_filter=unlabelled")
    assert unlab_resp.status_code == 200
    assert b"Unlabelled" in unlab_resp.data

    # Selected detail view
    sel_resp = client.get("/mutations?selected=Y220C")
    assert sel_resp.status_code == 200
    assert b"Selected Variant Detail" in sel_resp.data
    assert b"Non-functional" in sel_resp.data

    # Out-of-range position and invalid mutation string handled gracefully
    bad_pos = client.get("/mutations?q=999")
    assert bad_pos.status_code == 200
    assert b"Invalid Variant or Position Input" in bad_pos.data

    bad_var = client.get("/mutations?q=Z999X")
    assert bad_var.status_code == 200
    assert b"Invalid Variant or Position Input" in bad_var.data

    # Valid empty cross-filter result (e.g. Y220C in TAD)
    empty_resp = client.get("/mutations?q=220&domain=TAD")
    assert empty_resp.status_code == 200
    assert b"0 matching variants" in empty_resp.data


def test_structure_explorer_mapping_measurements_and_missing_coverage():
    from src.structure_explorer import lookup_residue_structure

    # Unit check canonical mapping & NaN preservation
    y220 = lookup_residue_structure(position_raw=220, mutation_raw="Y220C")
    assert y220["error"] is None
    assert y220["residue"]["canonical_wt_aa"] == "Y"
    assert y220["residue"]["pdb_wt_aa"] == "Y"
    assert y220["residue"]["has_dbd_structure"] is True
    meas_map = {m["key"]: m for m in y220["residue"]["measurements"]}
    assert meas_map["rsa_isolated_chain_a"]["formatted"] == "0.0795"
    assert meas_map["protein_contact_count_5a"]["formatted"] == "14"

    unmapped = lookup_residue_structure(position_raw=2)
    assert unmapped["error"] is None
    assert unmapped["residue"]["canonical_wt_aa"] == "E"
    assert unmapped["residue"]["pdb_wt_aa"] is None
    assert unmapped["residue"]["has_dbd_structure"] is False
    for m in unmapped["residue"]["measurements"]:
        assert m["available"] is False
        assert m["raw"] is None

    # HTTP route checks
    client = app.test_client()
    y220_resp = client.get("/structure?position=220&mutation=Y220C")
    assert y220_resp.status_code == 200
    assert b"0.0795" in y220_resp.data
    assert b"31.68" in y220_resp.data
    assert b"28.76" in y220_resp.data
    assert b"PDB 9BR4" in y220_resp.data
    assert b"PC-9859" in y220_resp.data
    assert b"/evidence?q=Y220C" in y220_resp.data

    assert b"Mostly Buried Core" in y220_resp.data

    v147_resp = client.get("/structure?q=V147L")
    assert v147_resp.status_code == 200
    assert b"Residue 147" in v147_resp.data
    assert b"Valine (V)" in v147_resp.data
    assert b"Partially Exposed" in v147_resp.data
    assert b"V147L" in v147_resp.data
    assert b"advanced-details" in v147_resp.data

    r248_resp = client.get("/structure?position=248")
    assert r248_resp.status_code == 200
    assert b"Directly Contacts DNA" in r248_resp.data

    c176_resp = client.get("/structure?position=176")
    assert c176_resp.status_code == 200
    assert b"Coordinates Structural Zn" in c176_resp.data

    miss_resp = client.get("/structure?position=337")
    assert miss_resp.status_code == 200
    assert b"Outside 4HJE Structural Coverage (NaN)" in miss_resp.data
    assert b"Not covered (NaN)" in miss_resp.data

    bad_resp = client.get("/structure?position=999")
    assert bad_resp.status_code == 200
    assert b"Invalid Position or Mutation Input" in bad_resp.data


def test_evidence_search_supported_unsupported_and_cross_navigation():
    from src.evidence import search_evidence

    # Unit checks for curated vs unsupported mutations
    v147l_ev = search_evidence("V147L")
    assert v147l_ev["error"] is None
    assert v147l_ev["has_curated_evidence"] is True
    assert v147l_ev["curated_matches"][0]["mutation"] == "V147L"
    assert v147l_ev["general_assay_detail"]["observed_nci_class"] == "Partially functional"

    y220c_ev = search_evidence("220")
    assert y220c_ev["error"] is None
    assert y220c_ev["has_curated_evidence"] is True
    assert y220c_ev["curated_matches"][0]["mutation"] == "Y220C"

    # Non-Y220C substitution at residue 220 must not pretend to have Y220C resistance evidence
    y220h_ev = search_evidence("Y220H")
    assert y220h_ev["error"] is None
    assert y220h_ev["has_curated_evidence"] is False

    r248w_ev = search_evidence("R248W")
    assert r248w_ev["error"] is None
    assert r248w_ev["has_curated_evidence"] is False
    assert r248w_ev["general_assay_detail"]["observed_nci_class"] == "Non-functional"

    # Route checks
    client = app.test_client()
    ev_v147l = client.get("/evidence?q=V147L")
    assert ev_v147l.status_code == 200
    assert b"de la Cruz et al." in ev_v147l.data
    assert b"Cancer Discovery" in ev_v147l.data
    assert b"/structure?position=147&amp;mutation=V147L" in ev_v147l.data
    assert b"/mutations?q=V147L&amp;selected=V147L" in ev_v147l.data
    assert b"/functional-analysis?mutation=V147L" in ev_v147l.data

    ev_y220c = client.get("/evidence?q=Y220C")
    assert ev_y220c.status_code == 200
    assert b"10.1021/acsmedchemlett.4c00379" in ev_y220c.data

    ev_unsup = client.get("/evidence?q=R248W")
    assert ev_unsup.status_code == 200
    assert b"No curated evidence available" in ev_unsup.data
    assert b"General NCI TP53 Assay Context" in ev_unsup.data

    ev_bad = client.get("/evidence?q=Z999X")
    assert ev_bad.status_code == 200
    assert b"Invalid Search Query" in ev_bad.data

    # Two-layer UI assertions across pages
    mut_detail = client.get("/mutations?selected=Y220C")
    assert mut_detail.status_code == 200
    assert b"EXPERIMENTAL OBSERVATION (NCI LAB ASSAY)" in mut_detail.data
    assert b"MACHINE LEARNING MODEL PREDICTION" in mut_detail.data
    assert b"advanced-details" in mut_detail.data

    assert b"ESTABLISHED OBSERVATIONS" in ev_v147l.data
    assert b"HYPOTHESES &amp; UNKNOWNS" in ev_v147l.data
    assert b"advanced-details" in ev_v147l.data

    fa_resp = client.post("/functional-analysis", data={"mutation": "Y220C"})
    assert fa_resp.status_code == 200
    assert b"WHAT THE ML MODEL SAYS" in fa_resp.data
    assert b"advanced-details" in fa_resp.data
