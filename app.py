"""Flask entry point for FIELDNOTES (TP53 Y220C Research Platform)."""

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

APP_STATUS_PAYLOAD = {
    "project": "Evidence-Integrated TP53 Y220C Secondary Variant Analysis and Structural Visualization System",
    "brand": "FIELDNOTES",
    "status": "frontend_foundation",
    "datasets_loaded": False,
    "models_trained": False,
    "note": (
        "Research-support prototype in frontend foundation stage. "
        "Not a clinical diagnostic system or validated drug-resistance predictor."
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
        return jsonify(APP_STATUS_PAYLOAD)
    return render_template("overview.html", active_page="overview")


@app.route("/mutations")
def mutations():
    """Render the Mutation Explorer development-state page."""
    return render_template("mutations.html", active_page="mutations")


@app.route("/functional-analysis")
def functional_analysis():
    """Render the Functional Analysis development-state page."""
    return render_template("functional_analysis.html", active_page="functional_analysis")


@app.route("/structure")
def structure():
    """Render the Structure Viewer development-state page."""
    return render_template("structure.html", active_page="structure")


@app.route("/evidence")
def evidence():
    """Render the Evidence & Literature development-state page."""
    return render_template("evidence.html", active_page="evidence")


@app.route("/api/status")
def api_status():
    """Return explicit application status metadata as JSON."""
    return jsonify(APP_STATUS_PAYLOAD)


if __name__ == "__main__":
    app.run(debug=True)
