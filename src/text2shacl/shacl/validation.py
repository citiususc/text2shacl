"""Validate SHACL syntax and SHACL for SHACL profiles."""

from pathlib import Path

from rdflib import Graph
from rdflib.namespace import RDF, SH
from rdflib.util import guess_format

from text2shacl.text.bounds import clip_prose

# The pySHACL report text shown in a validation result (characters; cut visibly). The verdict and the
# report graph are never cut.
MAX_REPORT_TEXT = 5000

# The one vocabulary of validation categories. The Constraint Validator has exactly five layers; a
# SHACL-for-SHACL profile check is a separate, later mechanism with its own category, recorded in the same check lists.
VALIDATOR_LAYERS = ("RDF_STRUCTURE", "SHACL_META", "PLAN_CONSISTENCY", "IRI_SAFETY", "PROVENANCE")
PROFILE_CATEGORY = "SHACL_PROFILE"
VALIDATION_CATEGORIES = (*VALIDATOR_LAYERS, PROFILE_CATEGORY)
GENERIC_SHACL_PROFILE_NAME = "shacl-shacl.ttl"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
GENERIC_SHACL_PROFILE_PATH = PACKAGE_ROOT / "resources" / "validation" / GENERIC_SHACL_PROFILE_NAME

def _rdf_format(filename):
    guessed = guess_format(filename or "") if filename else None
    return guessed or "turtle"

def validation_profiles_from_payload(request):
    """Return the normalized domain validation profiles of one request."""
    validation = request.get("validation") if isinstance(request.get("validation"), dict) else {}
    profiles = validation.get("profiles") or []
    if not isinstance(profiles, list):
        return []
    out = []
    for idx, item in enumerate(profiles):
        if isinstance(item, str):
            content = item
            name = f"profile-{idx + 1}.ttl"
        elif isinstance(item, dict):
            content = item.get("content") or ""
            name = item.get("name") or item.get("filename") or f"profile-{idx + 1}.ttl"
        else:
            continue
        if content.strip():
            out.append({"name": name, "content": content})
    return out

def _generic_validation_profile():
    with open(GENERIC_SHACL_PROFILE_PATH, "r", encoding="utf-8") as handle:
        return {
            "name": GENERIC_SHACL_PROFILE_NAME,
            "content": handle.read(),
            "scope": "generic",
            "path": GENERIC_SHACL_PROFILE_PATH,
        }

def _validation_metadata(generic_profile, domain_profiles):
    domain_names = [profile.get("name") or f"profile-{idx + 1}.ttl" for idx, profile in enumerate(domain_profiles)]
    active_profiles = ([generic_profile] if generic_profile else []) + list(domain_profiles)
    return {
        "profile_count": len(active_profiles),
        "profile_names": [profile.get("name") or f"profile-{idx + 1}.ttl" for idx, profile in enumerate(active_profiles)],
        "generic_profile_active": bool(generic_profile),
        "generic_profile_name": generic_profile["name"] if generic_profile else None,
        "domain_profile_count": len(domain_profiles),
        "domain_profile_names": domain_names,
        "validation_level": "syntax+generic+profile" if domain_profiles else "syntax+generic",
    }

def _validation_scope_text(metadata):
    if metadata.get("domain_profile_count"):
        names = ", ".join(metadata.get("domain_profile_names") or [])
        return f"generic SHACL for SHACL + domain profile ({names})"
    return "generic SHACL for SHACL"


def _validation_result_counts(report_graph):
    """Return stable severity counts from a pySHACL validation report."""
    results = set(report_graph.subjects(RDF.type, SH.ValidationResult))
    counts = {
        "result_count": len(results),
        "violation_count": 0,
        "warning_count": 0,
        "info_count": 0,
    }
    severity_keys = {
        SH.Violation: "violation_count",
        SH.Warning: "warning_count",
        SH.Info: "info_count",
    }
    for result in results:
        key = severity_keys.get(report_graph.value(result, SH.resultSeverity))
        if key:
            counts[key] += 1
    return counts


def validate_shape_content(shape, prefixes="", profiles=None, *, inference="rdfs", include_generic=True):
    """Validate generated SHACL as Turtle and active SHACL for SHACL profiles.

    The inference override is internal. Public validation retains RDFS inference;
    large ontology-derived external input graphs use ``none`` because the bundled
    SHACL-for-SHACL profile does not require an inferred data-graph closure.
    ``include_generic`` False leaves the packaged generic profile out (the
    domain profiles, if any, still apply).
    """
    domain_profiles = profiles or []
    try:
        generic_profile = _generic_validation_profile() if include_generic else None
    except Exception as exc:
        metadata = _validation_metadata(None, domain_profiles)
        return {
            "valid": False,
            "syntax_valid": None,
            "profile_valid": False,
            **metadata,
            "error": f"Generic SHACL for SHACL profile '{GENERIC_SHACL_PROFILE_NAME}' could not be loaded: {exc}",
            "error_type": "profile",
            "message": "The generic SHACL for SHACL profile could not be loaded.",
        }
    metadata = _validation_metadata(generic_profile, domain_profiles)
    active_profiles = ([generic_profile] if generic_profile else []) + list(domain_profiles)
    full_shape = f"{prefixes or ''}\n{shape or ''}"

    try:
        data_graph = Graph(bind_namespaces="none")
        data_graph.parse(data=full_shape, format="turtle")
    except Exception as exc:
        return {
            "valid": False,
            "syntax_valid": False,
            "profile_valid": None,
            **metadata,
            "error": str(exc),
            "error_type": "parse",
            "message": "Generated shape is not valid Turtle.",
        }

    try:
        from pyshacl import validate as pyshacl_validate
    except Exception as exc:
        return {
            "valid": False,
            "syntax_valid": True,
            "profile_valid": False,
            **metadata,
            "error": f"pyshacl is required for shape validation profiles: {exc}",
            "error_type": "profile",
            "message": "Shape validation profile could not run because pyshacl is not installed.",
        }

    shapes_graph = Graph(bind_namespaces="none")
    try:
        for profile in active_profiles:
            shapes_graph.parse(
                data=profile["content"],
                format=_rdf_format(profile["name"]),
                publicID=profile["name"],
            )
    except Exception as exc:
        return {
            "valid": False,
            "syntax_valid": True,
            "profile_valid": False,
            **metadata,
            "error": str(exc),
            "error_type": "profile",
            "message": "One of the shape validation profile files could not be parsed.",
        }

    try:
        conforms, report_graph, report_text = pyshacl_validate(
            data_graph=data_graph,
            shacl_graph=shapes_graph,
            inference=inference,
            abort_on_first=False,
            allow_infos=True,
            allow_warnings=True,
            meta_shacl=False,
            advanced=True,
        )
    except Exception as exc:
        return {
            "valid": False,
            "syntax_valid": True,
            "profile_valid": False,
            **metadata,
            "error": str(exc),
            "error_type": "profile",
            "message": "Shape validation profile execution failed.",
        }

    report_text = str(report_text or "").strip()
    result_counts = _validation_result_counts(report_graph)
    if conforms:
        return {
            "valid": True,
            "syntax_valid": True,
            "profile_valid": True,
            **metadata,
            **result_counts,
            "error": None,
            "error_type": "none",
            "report_text": report_text,
            "message": f"Valid Turtle / SHACL. {_validation_scope_text(metadata)} OK.",
        }

    return {
        "valid": False,
        "syntax_valid": True,
        "profile_valid": False,
        **metadata,
        **result_counts,
        "error": clip_prose(report_text, MAX_REPORT_TEXT) if report_text
        else "Shape validation profile reported non-conformance.",
        "report_text": clip_prose(report_text, MAX_REPORT_TEXT),
        "error_type": "profile",
        "message": f"Generated shape does not conform to active SHACL for SHACL validation ({_validation_scope_text(metadata)}).",
    }
