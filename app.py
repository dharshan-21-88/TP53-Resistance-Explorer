"""Flask entry point for FIELDNOTES (TP53 Y220C Research Application)."""

from flask import Flask, jsonify, render_template, request

from src.predictor import (
    artifacts_ready,
    load_model_metadata,
    predict_variant,
    search_mutations,
)

app = Flask(__name__)


def get_status_payload():
    """Build live application status payload from disk artifacts."""
    ready = artifacts_ready()
    return {
        "project": "Evidence-Integrated TP53 Y220C Secondary Variant Analysis and Structural Visualization System",
        "brand": "FIELDNOTES",
        "status": "mvp_active" if ready["models_trained"] else "frontend_foundation",
        "datasets_loaded": ready["datasets_loaded"],
        "models_trained": ready["models_trained"],
        "note": (
            "Research-support prototype. Not a clinical diagnostic system or validated "
            "drug-resistance predictor."
        ),
    }


@app.route("/")
def index():
    """Render the FIELDNOTES Overview page, or return JSON if explicitly requested."""
    wants_json = request.args.get("format") == "json" or (
        request.accept_mimetypes["application/json"]
        > request.accept_mimetypes["text/html"]
    )
    if wants_json:
        return jsonify(get_status_payload())
    metadata = load_model_metadata()
    return render_template("overview.html", active_page="overview", metadata=metadata)


@app.route("/mutations")
def mutations():
    """Render the Mutation Explorer with live filtering over the audited missense corpus."""
    query = request.args.get("q", "").strip()
    domain = request.args.get("domain", "").strip()
    label_filter = request.args.get("label_filter", "all").strip()
    results = search_mutations(query=query, domain=domain, label_filter=label_filter)
    return render_template(
        "mutations.html",
        active_page="mutations",
        query=query,
        domain=domain,
        label_filter=label_filter,
        results=results,
    )


@app.route("/functional-analysis", methods=["GET", "POST"])
def functional_analysis():
    """Render Functional Analysis with real CV evaluation and single-variant prediction."""
    metadata = load_model_metadata()
    mutation_input = ""
    if request.method == "POST":
        mutation_input = request.form.get("mutation", "").strip()
    else:
        mutation_input = request.args.get("mutation", "").strip()

    prediction = None
    error_message = None
    if mutation_input:
        try:
            prediction = predict_variant(mutation_input)
        except (ValueError, FileNotFoundError) as exc:
            error_message = str(exc)

    return render_template(
        "functional_analysis.html",
        active_page="functional_analysis",
        metadata=metadata,
        mutation_input=mutation_input,
        prediction=prediction,
        error_message=error_message,
    )


@app.route("/api/predict", methods=["GET", "POST"])
def api_predict():
    """Predict general TP53 functional class for a canonical missense variant."""
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        mutation = payload.get("mutation") or request.form.get("mutation", "")
    else:
        mutation = request.args.get("mutation", "")

    try:
        result = predict_variant(mutation)
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503


@app.route("/structure")
def structure():
    """Render the Structure Viewer page (PDB 9BR4 integration pending)."""
    return render_template("structure.html", active_page="structure")


@app.route("/evidence")
def evidence():
    """Render Evidence Archive with the V147L / Y220C secondary alteration case study."""
    v147l_info = None
    y220c_info = None
    try:
        v147l_info = predict_variant("V147L")
        y220c_info = predict_variant("Y220C")
    except (ValueError, FileNotFoundError):
        pass
    return render_template(
        "evidence.html",
        active_page="evidence",
        v147l=v147l_info,
        y220c=y220c_info,
    )


@app.route("/api/status")
def api_status():
    """Return explicit application status metadata as JSON."""
    return jsonify(get_status_payload())


if __name__ == "__main__":
    app.run(debug=True)
