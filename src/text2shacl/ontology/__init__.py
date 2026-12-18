"""Text2SHACL's generic ontology infrastructure: no workflow, benchmark, agent or model.

``text2shacl.ontology`` keeps the whole API of the former module ``text2shacl/ontology.py`` (parsing, namespace analysis,
term list, vocabulary primitives), served from its submodules:

* ``parsing``      ``guess_format``, ``parse_ontology_graph``, ``SHARED_ONTOLOGIES``, ``shared_ontology_graph``
* ``namespaces``   ``analyze_base_namespace``, ``build_prefix_block``
* ``terms``        ``ontology_entities`` (the plain term list), ``parse_ontology``, ``qname``, ``label_for``, ...
* ``vocabulary``   ``DOMAIN_PREDICATES``, ``RANGE_PREDICATES``, ``rdf_list_members``, ``hierarchy_closure``

and, imported explicitly:

* ``model``          the generic contracts: ``OntologyEntity``, ``OntologyExpression``, ``Declaration``, ``fact_key``,
                     ``ContractViolation`` (formerly in ``text2shacl.understanding.ontology_contracts``, which re-exports them)
* ``catalog``        ``OntologyCatalog`` / ``build_ontology_catalog`` (formerly ``text2shacl.ontology.catalog``)
* ``schema_reader``  ``OntologySchemaReader`` (formerly ``text2shacl.ontology.schema_reader``)
* ``loader``, ``store``  full-ontology loading and the persistent catalog cache

The former module's names resolve lazily (PEP 562): importing ``text2shacl.ontology.model`` (and so
``text2shacl.understanding.ontology_contracts``) loads no rdflib, as before the move. ``text2shacl.ontology.X`` is the very object
``text2shacl.ontology.<submodule>.X``; to replace a function for a test, patch the submodule that defines it
(``text2shacl.ontology.parsing.parse_ontology_graph``), which is where its callers look it up.
The modules ``text2shacl.ontology.catalog`` and ``text2shacl.ontology.schema_reader`` are aliases of ``catalog`` and
``schema_reader`` (the same module objects).
"""

from __future__ import annotations

import importlib

# name -> the submodule that defines it (every top-level name of the former text2shacl/ontology.py).
_EXPORTS = {
    'guess_format': 'parsing',
    'parse_ontology_graph': 'parsing',
    'SHARED_ONTOLOGIES': 'parsing',
    'shared_ontology_graph': 'parsing',
    '_ESSENTIAL_PREFIXES': 'namespaces',
    '_KNOWN_PREFIXES': 'namespaces',
    '_STANDARD_NAMESPACES': 'namespaces',
    '_ONTOLOGY_TERM_TYPES': 'namespaces',
    '_ontology_terms': 'namespaces',
    '_ontology_iris': 'namespaces',
    '_used_namespaces': 'namespaces',
    'inferred_known_prefixes': 'namespaces',
    '_namespace_matches_ontology': 'namespaces',
    'analyze_base_namespace': 'namespaces',
    '_split_namespace': 'namespaces',
    'build_prefix_block': 'namespaces',
    'SKOS': 'vocabulary',
    'DC': 'vocabulary',
    'DCTERMS': 'vocabulary',
    'SCHEMA': 'vocabulary',
    'SCHEMA_HTTPS': 'vocabulary',
    'DOMAIN_PREDICATES': 'vocabulary',
    'RANGE_PREDICATES': 'vocabulary',
    'rdf_list_members': 'vocabulary',
    'hierarchy_closure': 'vocabulary',
    'qname': 'terms',
    'label_for': 'terms',
    'first_object': 'terms',
    'comment_for': 'terms',
    'entity_note': 'terms',
    'add_entity': 'terms',
    'term_index': 'terms',
    'ontology_entities': 'terms',
    'parse_ontology': 'terms',
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
