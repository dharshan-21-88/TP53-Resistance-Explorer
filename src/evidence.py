"""Curated research evidence lookup grounded strictly in verified project sources."""

from __future__ import annotations

from typing import Dict, List, Optional

from src.features import parse_aachange
from src.predictor import get_mutation_detail, search_mutations

EVIDENCE_CATEGORIES = [
    {
        "id": "Experimentally observed",
        "code": "01",
        "tone": "blue",
        "description": (
            "Findings directly reported from patient progression samples, structural determination, "
            "or experimental transactivation assays in cited sources."
        ),
    },
    {
        "id": "Literature-supported interpretation",
        "code": "02",
        "tone": "neutral",
        "description": (
            "Context and comparative interpretation grounded in peer-reviewed sources, keeping "
            "model-system constructs and chemical probes distinct from clinical drugs."
        ),
    },
    {
        "id": "Proposed mechanism or hypothesis",
        "code": "03",
        "tone": "caution",
        "description": (
            "Proposed structural or binding-pocket effects awaiting direct experimental proof for "
            "the specific variant pair and clinical reactivator."
        ),
    },
    {
        "id": "Unknown / insufficient evidence",
        "code": "04",
        "tone": "caution",
        "description": (
            "Allelic cis/trans phasing, clinical prevalence, and drug-resistance causality that "
            "cannot be inferred from current project records."
        ),
    },
]

CURATED_SOURCES: Dict[str, Dict[str, Optional[str]]] = {
    "delacruz_2026": {
        "id": "delacruz_2026",
        "authors": "de la Cruz et al.",
        "year": "2026",
        "title": "Acquired On-Target Alterations Drive Clinical Resistance to p53-Y220C Reactivators",
        "publication": "Cancer Discovery, 16:677–685 (2026)",
        "doi": None,
    },
    "vu_2025_9br4": {
        "id": "vu_2025_9br4",
        "authors": "Vu et al.",
        "year": "2025",
        "title": "Structural characterization of p53 Y220C DNA-binding domain with PC-9859 (PDB 9BR4)",
        "publication": "ACS Medicinal Chemistry Letters (2025)",
        "doi": "10.1021/acsmedchemlett.4c00379",
    },
    "nci_tp53_r21": {
        "id": "nci_tp53_r21",
        "authors": "Ishioka et al. / NCI TP53 Database r21",
        "year": "r21",
        "title": "MutationView_r21.csv & FunctionIshiokaDownload_r21.csv",
        "publication": "NCI TP53 Database release 21 (yeast transactivation assays)",
        "doi": None,
    },
}

CURATED_VARIANTS: List[Dict[str, object]] = [
    {
        "mutation": "Y220C",
        "position": 220,
        "summary": (
            "Primary target alteration for p53-Y220C small-molecule reactivators (rezatapopt / PC14586); "
            "classified Non-functional in general NCI TP53 r21 transactivation assays."
        ),
        "plain_established": (
            "In lab tests without any drug, Y220C causes p53 to lose normal gene-activation function "
            "(Non-functional in NCI yeast assays). In cancer research, Y220C creates a surface cavity that "
            "targeted reactivator drugs such as rezatapopt aim to stabilize (de la Cruz et al., 2026; Cancer Discovery)."
        ),
        "plain_uncertain": (
            "Exactly how each secondary mutation alters binding of clinical rezatapopt, and how individual "
            "patients will respond clinically, cannot be predicted by this research tool. PDB 9BR4 shows a "
            "related lab probe (PC-9859, DOI: 10.1021/acsmedchemlett.4c00379), which is not identical to clinical rezatapopt."
        ),
        "entries": [
            {
                "category": "Experimentally observed",
                "source_id": "delacruz_2026",
                "statement": (
                    "TP53 Y220C is the primary missense target of p53-Y220C reactivators; acquired "
                    "on-target TP53 alterations can emerge in clinical resistance to p53-Y220C reactivators."
                ),
            },
            {
                "category": "Experimentally observed",
                "source_id": "nci_tp53_r21",
                "statement": (
                    "In the audited NCI TP53 r21 single-mutant yeast transactivation assay dataset, "
                    "Y220C alone is labelled Non-functional (general loss of transactivation, not drug resistance)."
                ),
            },
            {
                "category": "Literature-supported interpretation",
                "source_id": "vu_2025_9br4",
                "statement": (
                    "PDB 9BR4 (Chain B, 1.70 Å) captures thermostabilized p53 Y220C DBD (with background "
                    "M133L/V203A/N239Y/N268D and P92G/L93S) bound to probe PC-9859; PC-9859 is not identical "
                    "to clinical rezatapopt (PC14586)."
                ),
            },
            {
                "category": "Proposed mechanism or hypothesis",
                "source_id": "delacruz_2026",
                "statement": (
                    "Specific secondary substitutions altering the Y220C cleft or core stability are proposed "
                    "mechanisms of reactivator resistance pending direct experimental confirmation per variant."
                ),
            },
            {
                "category": "Unknown / insufficient evidence",
                "source_id": "delacruz_2026",
                "statement": (
                    "Patient-level resistance thresholds, unphased variant co-occurrence, and clinical outcome "
                    "prediction remain outside what this research-support platform can establish."
                ),
            },
        ],
    },
    {
        "mutation": "V147L",
        "position": 147,
        "summary": (
            "Documented Y220C secondary-alteration case study contrasting Partially functional "
            "single-mutant NCI transactivation status with acquired on-target reactivator resistance context."
        ),
        "plain_established": (
            "Tested on its own in NCI yeast assays, V147L retains partial function (Partially functional) — "
            "it is not a complete loss-of-function variant by itself. Separately, de la Cruz et al. (2026, Cancer Discovery) "
            "investigated secondary on-target TP53 alterations like V147L in the context of p53-Y220C reactivators."
        ),
        "plain_uncertain": (
            "Whether V147L sits on the same DNA copy as Y220C (in cis) or the opposite copy (in trans) cannot be "
            "assumed without direct phasing data. Any claim that V147L changes drug pocket shape or drug binding "
            "is still a hypothesis unless directly proved experimentally with clinical rezatapopt."
        ),
        "entries": [
            {
                "category": "Experimentally observed",
                "source_id": "nci_tp53_r21",
                "statement": (
                    "As an isolated single variant in the audited NCI TP53 r21 dataset, V147L is labelled "
                    "Partially functional in general yeast transactivation assays — distinct from Y220C/V147L drug response."
                ),
            },
            {
                "category": "Literature-supported interpretation",
                "source_id": "delacruz_2026",
                "statement": (
                    "Included in this project based on de la Cruz et al. (2026) as a secondary TP53 alteration "
                    "context examined alongside Y220C during p53-Y220C reactivator investigation."
                ),
            },
            {
                "category": "Proposed mechanism or hypothesis",
                "source_id": "delacruz_2026",
                "statement": (
                    "Whether V147L perturbs the Y220C drug-binding pocket or reactivator engagement is treated "
                    "strictly as a mechanistic hypothesis unless directly proven in compound-specific assays."
                ),
            },
            {
                "category": "Unknown / insufficient evidence",
                "source_id": "delacruz_2026",
                "statement": (
                    "Do not infer that Y220C and V147L reside in cis without direct allelic phasing evidence, "
                    "and do not treat single-variant assay classification or tumour occurrence as proof of "
                    "clinical drug resistance."
                ),
            },
        ],
    },
]


def _attach_sources(variant_record: Dict[str, object]) -> Dict[str, object]:
    """Return a copy of a curated record with full source objects attached."""
    enriched_entries = []
    for entry in variant_record["entries"]:
        src = CURATED_SOURCES[entry["source_id"]]
        enriched_entries.append(
            {
                "category": entry["category"],
                "statement": entry["statement"],
                "source": src,
            }
        )
    return {
        "mutation": variant_record["mutation"],
        "position": variant_record["position"],
        "summary": variant_record["summary"],
        "plain_established": variant_record["plain_established"],
        "plain_uncertain": variant_record["plain_uncertain"],
        "entries": enriched_entries,
    }


def search_evidence(query_raw: object = "") -> Dict[str, object]:
    """Search curated literature records by canonical mutation notation or residue position."""
    query_str = str(query_raw).strip() if query_raw is not None else ""
    query_clean = query_str.upper()

    if not query_clean:
        return {
            "has_query": False,
            "query": "",
            "error": None,
            "curated_matches": [_attach_sources(rec) for rec in CURATED_VARIANTS],
            "has_curated_evidence": True,
            "general_assay_detail": None,
            "general_position_variants": [],
            "target_position": None,
            "target_mutation": None,
            "categories": EVIDENCE_CATEGORIES,
            "sources": list(CURATED_SOURCES.values()),
        }

    error: Optional[str] = None
    target_mutation: Optional[str] = None
    target_position: Optional[int] = None
    curated_matches: List[Dict[str, object]] = []
    general_assay_detail: Optional[Dict[str, object]] = None
    general_position_variants: List[Dict[str, object]] = []

    if query_clean.isdigit() or (query_clean.startswith("-") and query_clean[1:].isdigit()):
        pos_val = int(query_clean)
        if 1 <= pos_val <= 393:
            target_position = pos_val
            for rec in CURATED_VARIANTS:
                if rec["position"] == pos_val:
                    curated_matches.append(_attach_sources(rec))
            pos_search = search_mutations(query=str(pos_val), limit=20, page=1)
            general_position_variants = pos_search.get("records", [])
        else:
            error = f"Residue position {pos_val} is outside canonical human TP53 (1–393)."
    else:
        try:
            _, parsed_pos, _ = parse_aachange(query_clean)
            target_mutation = query_clean
            target_position = parsed_pos
            for rec in CURATED_VARIANTS:
                if rec["mutation"] == target_mutation:
                    curated_matches.append(_attach_sources(rec))
            general_assay_detail = get_mutation_detail(target_mutation)
        except ValueError as exc:
            error = str(exc)

    return {
        "has_query": True,
        "query": query_clean,
        "error": error,
        "curated_matches": curated_matches,
        "has_curated_evidence": len(curated_matches) > 0,
        "general_assay_detail": general_assay_detail,
        "general_position_variants": general_position_variants,
        "target_position": target_position,
        "target_mutation": target_mutation,
        "categories": EVIDENCE_CATEGORIES,
        "sources": list(CURATED_SOURCES.values()),
    }
