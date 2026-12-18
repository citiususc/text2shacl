"""Classify combined-document violations by their unique item and constraint owner."""

from text2shacl.shacl.profiles import attribute

TEXT2SHACL_MATERIAL = "TEXT2SHACL_MATERIAL"
DOCUMENT_INTERACTION = "DOCUMENT_INTERACTION"


def classify_combined(graph, roots, results):
    """Return recoverable findings by owner and every classified violation."""
    owned, orphans = attribute(graph, dict(roots), results)
    found = [(result, DOCUMENT_INTERACTION, None) for result in orphans] + [
        (result, TEXT2SHACL_MATERIAL, owner) for owner, items in owned.items() for result in items]
    return owned, found
