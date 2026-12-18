"""Public projections of canonical persisted records; never raw file passthrough."""
import json
import re

from text2shacl.runtime.persistence.records import load_case_details, load_phase_records
from .errors import ServiceError, not_found

# Only business records can cross this boundary. In particular no generic input,
# output, raw, prompt, message, model_io, filesystem references or exception details.
FIELDS = frozenset('''id constraint_id statement_id text label description status valid document_complete
    result_status type kind iri uri role value lexical_form datatype language property class target targets
    target_iri target_kind property_iri property_type path paths min_count max_count count min max operator op
    operands arguments children constraint constraints atomic_constraints subject predicate object
    route reason_code code reason review_required review_reasons reviews assumptions semantic_reviews
    semantic_assumptions contributions included included_items excluded_items missing_items
    term terms mentions mention_id linked_terms candidates links link_id selected selected_iri selection
    constraint_text interpretation grounded semantic_family family source scope severity decision decisions
    grounded_constraints target_selection ontology_target_selections semantic_groundings resolved_values
    explicit_terms constraint_plans route_history core_artifacts sparql_artifacts constraint_validations
    constraint_critiques constraint_corrections recovery_attempts artifact_versions integration_result
    serialization_result final_document_validation composition_plans ontology_linking_results
    requirement_linking_results ontology_contexts semantic_clarifications excluded_statements unresolved_candidates
    shape_iris shape_iri shape shape_text shacl query sparql algebra ir plan artifact artifacts validation
    conforms report results focus_node result_path source_shape source_constraint_component detail
    complete document_rounds generated_valid final_valid composed uncomposed constraints_count triples
    model_calls input_tokens output_tokens embedding_tokens physical_attempts tokens run counters constraints
    calls_reporting calls_not_reporting seconds duration_ms durations timing budget_usage budgets
    mode format version digest sha256 document_sha256 namespace prefix prefixes cardinality
    option_id options selected_option_ids action note confidence score evidence evidence_ids origins
    classes properties individuals name axiom expression expressions components quantifier relation
    implementation implementation_route implementation_kind atomic_id included_constraint_ids
    minCount maxCount class_iri property_path qualified_value_shape has_value node_kind pattern flags
    deactivated equals disjoint less_than less_than_or_equals in_values and or not xone
    has_class object_iri integer decimal boolean string date datetime
    review_id comment materiality anchors anchor_id fragment turtle truncated params expression_path'''.split())
# The last line: a Review's public fields — its id, the comment written for a person, its materiality,
# its anchors (the shape, the path and the anchored Turtle fragment of the generated document) and its parameters
# (ontology terms; filtered again by this list). The informative reviews of GET /reviews are the result's Reviews.


# A review reason crosses as its stage and code, the controlled vocabularies the Turtle comment shows too. Its free
# ``detail`` stays in the private record: it can carry a provider's error body or an exception's text, the
# operator's diagnostic.
REASON_FIELDS = ('stage', 'code')


def _reason(reason):
    return {key: project(reason[key]) for key in REASON_FIELDS if key in reason} if isinstance(reason, dict) else None


# The document's contradiction diagnostics have a schema of their own, projected field by field: the demonstrated
# contradictions (``text2shacl.shacl.contradictions``) with their policy and limitation. A check that could not run
# is public as ``contradictions: null``; its ``error`` (an exception's text) stays in the private record, like a
# review reason's detail.
CONTRADICTION_FIELDS = ('kind', 'status', 'targets', 'path', 'lower_bound', 'upper_bound', 'constraint_ids', 'scope')
TARGET_FIELDS = ('predicate', 'object')
BOUND_FIELDS = ('component', 'value', 'constraint_id', 'root_shape', 'property_shape')


def _pick(value, fields):
    return {key: project(value[key]) for key in fields if key in value} if isinstance(value, dict) else None


def _contradiction(finding):
    if not isinstance(finding, dict):
        return None
    public = {}
    for key in CONTRADICTION_FIELDS:
        if key not in finding:
            continue
        child = finding[key]
        if key == 'targets':
            public[key] = [_pick(target, TARGET_FIELDS) for target in child] if isinstance(child, list) else None
        elif key in ('lower_bound', 'upper_bound'):
            public[key] = _pick(child, BOUND_FIELDS)
        else:
            public[key] = project(child)
    return public


def _diagnostics(value):
    if not isinstance(value, dict):
        return None
    found = value.get('contradictions')
    return {'policy': project(value.get('policy')), 'limitation': project(value.get('limitation')),
            'contradictions': [_contradiction(finding) for finding in found] if isinstance(found, list) else None}


# Keys whose values are projected by their own schema rather than by FIELDS.
STRUCTURED = {'review_reasons': lambda child: [_reason(reason) for reason in child] if isinstance(child, list)
              else project(child),
              'document_diagnostics': _diagnostics}


def public_key(key):
    return key in FIELDS or key in STRUCTURED or re.fullmatch(r'C[1-9][0-9]*', key) is not None


def project(value):
    if isinstance(value, dict):
        return {key: STRUCTURED[key](child) if key in STRUCTURED else project(child)
                for key, child in value.items() if public_key(key)}
    if isinstance(value, (tuple, list)):
        return [project(child) for child in value]
    if isinstance(value, str):
        if any(marker in value for marker in ('/home/', 'model_io', 'Bearer ', 'file://')):
            return None
        return value
    return value if value is None or type(value) in (bool, int, float) else None


def _held(method):
    """A reader of the workspace's files holds them for the whole read, the job's lookup included: a deletion meanwhile
    is the retryable 409 of a workspace in use, never a file vanishing under
    the read. Shared holds nest (an answer's or an announcement's read inside a run's own hold)."""
    def read(self, workspace, *args, **kwargs):
        with self.service.workspaces.lease(workspace):
            return method(self, workspace, *args, **kwargs)
    read.__name__, read.__doc__ = method.__name__, method.__doc__
    return read


class Results:
    def __init__(self, service):
        self.service = service

    def location(self, workspace, run, item=None):
        job = self.service.jobs.get(workspace, run)
        directory = self.service.executor.directory(workspace, run)
        if item is not None:
            payload, _ = self.service.executor.payload(workspace, run)
            if item not in {entry['_item_id'] for entry in payload.get('items', [])}:
                raise not_found()
            from text2shacl.config.loader import safe_item_id
            directory = directory / 'items' / safe_item_id(item)
        return job, directory

    @_held
    def items(self, workspace, run):
        job = self.service.jobs.get(workspace, run)
        payload, _ = self.service.executor.payload(workspace, run)
        if not payload.get('items'):
            raise not_found()
        directory = self.service.executor.directory(workspace, run)
        parent = json.loads((directory / 'result.json').read_text()) if (directory / 'result.json').exists() else {}
        recorded = {entry['id']: entry for entry in parent.get('items', [])}
        from text2shacl.config.loader import safe_item_id
        for entry in payload['items']:
            path = directory / 'items' / safe_item_id(entry['_item_id'])
            if entry['_item_id'] not in recorded and (path / 'result.json').exists():
                result = json.loads((path / 'result.json').read_text())
                recorded[entry['_item_id']] = {'status': result.get('result_status') or result.get('status')}
        return [dict(item_id=entry['_item_id'], status=recorded.get(entry['_item_id'], {}).get('status', 'PENDING'),
                     partial=job['status'] != 'COMPLETED') for entry in payload['items']]

    @_held
    def result(self, workspace, run, item=None):
        job, directory = self.location(workspace, run, item)
        path = directory / 'result.json'
        if not path.exists():
            raise ServiceError('INVALID_TRANSITION', 'A result is not persisted yet.', 409)
        record = json.loads(path.read_text())
        details = load_case_details(str(directory)) if not record.get('batch') else {}
        return dict(run_id=run, item_id=item, status=record.get('result_status') or record.get('status'),
            valid=bool(record.get('valid', record.get('final_valid', False))),
            document_complete=bool(record.get('document_complete', False)), partial=job['status'] != 'COMPLETED',
            details=project({key: value for key, value in details.items() if key in FIELDS or key in STRUCTURED}))

    @_held
    def phase(self, workspace, run, phase, item=None):
        _, directory = self.location(workspace, run, item)
        if not (directory / 'result.json').exists():
            return dict(persisted=False, data=None)
        parent = json.loads((directory / 'result.json').read_text())
        if parent.get('batch'):
            # A batch parent holds no phase records of its own: understanding and generation are each item's
            # (``/items/{item}/...``); a combined batch's one composition is its ``combined_result``.
            combined = parent.get('combined_result') if parent.get('combined') is True and phase == 'composition' \
                else None
            return dict(persisted=combined is not None, data=project(combined) if combined is not None else None)
        records = load_phase_records(str(directory))
        return dict(persisted=phase in records, data=project(records[phase]) if phase in records else None)

    @_held
    def shacl(self, workspace, run, item=None):
        _, directory = self.location(workspace, run, item)
        path = directory / 'shapes.ttl'
        if not path.exists():
            raise ServiceError('INVALID_TRANSITION', 'SHACL is not persisted yet.', 409)
        text = path.read_text()
        if any(marker in text for marker in ('/home/', 'model_io', 'Bearer ')):
            raise ServiceError('SERVICE_UNAVAILABLE', 'Artifact contains private metadata and cannot be published.', 503)
        return text
