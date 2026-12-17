"""historical replay normalization preserves RDF content and every status/reason byte."""
from tests.support.authorized_deltas import nominal_document, normalize, nominal_corrector_payload_hashes
import hashlib
from types import SimpleNamespace


def main():
    ready = '# Text2SHACL status: READY (all applicable automatic Text2SHACL checks passed)\n'
    review = '# Text2SHACL status: REVIEW_REQUIRED: human review recommended; reasons and Reviews in result.json\n'
    semantic = '<urn:example:s> <urn:example:p> "Text2SHACL" .\n# User note: Text2SHACL\n'
    checks = [nominal_document(ready).replace('SHARD', 'Text2SHACL') == ready,
              'REVIEW_REQUIRED' in nominal_document(review) and nominal_document(review) != nominal_document(ready),
              nominal_document(semantic) == semantic,
              nominal_document(nominal_document(ready + semantic)) == nominal_document(ready + semantic)]
    digest = lambda text: hashlib.sha256(text.encode()).hexdigest()
    material = {"document": ready, "rest": {"details": {"document_sha256": digest(ready)}}}
    checks.append(normalize(material)["rest"]["details"]["document_sha256"] == digest(nominal_document(ready)))
    material["rest"]["details"]["document_sha256"] = "incorrect-checksum"
    checks.append(normalize(material)["rest"]["details"]["document_sha256"] == "incorrect-checksum")
    # Use valid JSON and preserve the literal/product text while reversing only the reserved synthetic namespace.
    import json
    payload = json.dumps({"data_triples": '<urn:text2shacl:critic:case:x> <urn:example:p> "Text2SHACL" .'})
    run = SimpleNamespace(models={"corrector": SimpleNamespace(calls=[[
        SimpleNamespace(content="The constraint to correct, as JSON:\n" + payload)]])})
    hashes = nominal_corrector_payload_hashes(run)
    checks.append(hashes == {digest(payload): digest(payload.replace("urn:text2shacl:critic:", "urn:shard:critic:"))})
    print(f"{len(checks)} checks, {'all passed' if all(checks) else 'FAILED'}")
    return 0 if all(checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
