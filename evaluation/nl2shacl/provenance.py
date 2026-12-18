"""Where each reported metric comes from, and how it is counted — recorded in every manifest and metrics file.

``OFFICIAL_CODE``: computed by the framework's own scripts, run unmodified
(``official.run_script``). ``OFFICIAL_CODE_REIMPLEMENTED_STEPWISE``: the
official procedure, step by step, calling the official helpers, with what this
evaluation adds for reproducibility (a seed, a persisted graph) and never a
different judgement. ``PAPER_SPEC_RECONSTRUCTION``: no official code exists;
built from the paper's text on the official tools.

Denominators: the paper's text, its Figure 7 caption, the benchmark site and
the framework's code do not all agree. Every variant is computed and reported;
``canonical`` names the one this evaluation reports by default (the official
code's denominators). RDF-VR has exactly one value: parseable outputs / N, a
missing output (``output_shacl`` null, a FAILED case) being a parse failure,
as the framework's translator specification says. The official
``compute_metrics.py`` has a corner case there (it skips a null output and so
counts it as RDF-valid); it is documented and used only to cross-check the
official table, never reported as a second RDF-VR.
"""

FRAMEWORK = "DE-TUM/NL2SHACL-Framework @ 328bc5071c9c6ca00c707db99e416762f1e2eb90"
DATASET = "DE-TUM/NL2SHACL-Dataset @ 1115fea06a9d2a148a89571fedb9858ec3e01b41"
SHACL2FOL = "paolo7/SHACL2FOL @ ab2c7e801cd0df07d753cb6a5685bceffeb1e8fc (paper_v2), Vampire 4.9"

METRICS = {
    "gold_constraint_match": {
        "provenance": "TEXT2SHACL_EXTENSION",
        "source": "evaluation.metrics.structural.atoms (offline experimental)",
        "note": "Constraint-level structural matching, not semantic equivalence; not a published benchmark metric.",
        "denominators": {"micro": "summed constraint/target/path set counts", "macro": "defined per-record F1 values; "
                         "both-empty records excluded; all and complete-only records reported separately"}},
    "rdf_validity": {
        "provenance": "OFFICIAL_CODE", "source": f"{FRAMEWORK}: Shapes-Evaluation/run_evaluation.py "
                                                 "(validity) + compute_metrics.py",
        "denominators": {"canonical": "N: parseable outputs / N; a null output is a parse failure (RDF fail)"},
        "note": "the official compute_metrics.py skips a null output (counted RDF-valid): a corner case, "
                "documented, used only for the consistency check against the official table"},
    "spec_validity": {
        "provenance": "OFFICIAL_CODE", "source": f"{FRAMEWORK}: run_evaluation.py (validity: SHACL-SHACL)",
        "denominators": {"canonical": "outputs that parse as RDF (stage-conditional; = paper text and code); "
                                      "a null output never reaches this stage", "site": "N"}},
    "vocab_validity": {
        "provenance": "OFFICIAL_CODE", "source": f"{FRAMEWORK}: run_evaluation.py (validity: vocabulary)",
        "denominators": {"official_code": "records that are spec-valid (stage-conditional; = paper text)",
                         "site": "N"}},
    "emr_pms": {
        "provenance": "OFFICIAL_CODE", "source": f"{FRAMEWORK}: run_evaluation.py (structural) + compute_metrics.py",
        "denominators": {"official_code": "records valid for the structural stage (N_valid)",
                         "paper_text": "N (a record never evaluated counts as no match)"}},
    "aser": {
        "provenance": "OFFICIAL_CODE_REIMPLEMENTED_STEPWISE",
        "source": f"{FRAMEWORK}: evaluators.evaluate_semantic_graph_equivalence (SER in the code); RDFGraphGen "
                  "1.2.0 seeded, one graph per record persisted; pySHACL + the official _extract_focus_nodes",
        "denominators": {"official_code": "records whose data graph was generated (status success)",
                         "paper_text": "records whose data graph was generated AND validated",
                         "figure_caption_and_site": "N"}},
    "ler": {
        "provenance": "PAPER_SPEC_RECONSTRUCTION",
        "source": f"{SHACL2FOL}; no official LER implementation is published (framework, LLM-Eval artifact, "
                  "benchmark site, Zenodo record)",
        "denominators": {"paper_text": "records with a determined outcome (EQUIVALENT or NON_EQUIVALENT)",
                         "figure_caption": "N"}},
}
