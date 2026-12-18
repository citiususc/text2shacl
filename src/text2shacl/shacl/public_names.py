"""Deterministic checks for internal identifiers in plan-chosen public names.

Under the default conventions no public Shape name the Composer's plan chooses may expose Text2SHACL's internal identifiers:
a constraint id (``C1``), a requirement number (``R1``), an internal shape IRI's local name (``R1-C1``, ``R1-C1-prop``).
The names checked are only those the plan gives (NodeShapes, PropertyShapes, nested ``shape_names``); a name that keeps
an identity-sensitive ``fixed_iri`` is exempt, and nothing is ever renamed here. The restriction is lifted only when
the plan quotes, in ``internal_identifiers_requested``, one entire user COMPOSITION instruction (verbatim, normalized):
a deterministic grounding of the override in the user's own words, not a judgment of what the instruction means."""
from collections.abc import Mapping
from typing import List
import unicodedata

from .composition import composition_inventory, _name_iri

__all__ = ['DEFAULT_SHAPE_NAMESPACE', 'DEFAULT_SHAPE_PREFIX', 'internal_identifiers', 'public_name_problems',
           'normalized_instruction']

# The generated shapes' own identifier space and prefix when the configuration gives none — never derived from
# the ontology, never an HTTP IRI under someone else's domain. Each is configurable independently
# (generation.shape_namespace / generation.shape_prefix); the default prefix yields to shape2, shape3, ... only when the
# ontology or the request already binds "shape" to another namespace.
DEFAULT_SHAPE_NAMESPACE = 'urn:text2shacl:generated-shapes:'
DEFAULT_SHAPE_PREFIX = 'shape'


def normalized_instruction(text):
    """Normalize an entire user instruction for explicit override comparison."""
    return ' '.join(unicodedata.normalize('NFC', text).split()).casefold().rstrip('.;:,!').strip()


def _local(iri, namespace):
    if iri.startswith(namespace):
        return iri.removeprefix(namespace)
    return iri.rsplit('/', 1)[-1].rsplit('#', 1)[-1]


def internal_identifiers(contributions, shape_namespace) -> list:
    """Return identifier/kind/constraint records in stable contribution order."""
    result = []
    for contribution in contributions:
        key = contribution.key
        root = _local(contribution.root, shape_namespace)
        records = [(key, 'token'), (root, 'full')]
        constraint_id = key.rsplit('/', 1)[-1]  # a combined batch keys contributions '<item>/<constraint>'
        if constraint_id != key:
            records.append((constraint_id, 'token'))
        records.extend((_local(iri, shape_namespace), 'full') for iri in sorted(contribution.owned)
                       if iri.startswith(shape_namespace))
        if constraint_id and root.endswith('-' + constraint_id):
            prefix = root.removesuffix('-' + constraint_id)
            if prefix:
                records.append((prefix, 'token'))
        seen = set()
        for identifier, kind in records:
            if identifier and (identifier, kind) not in seen:
                result.append({'identifier': identifier, 'kind': kind, 'constraint': key})
                seen.add((identifier, kind))
    return result


def _token_in(identifier, name):
    start = name.find(identifier)
    while start >= 0:
        end = start + len(identifier)
        left = (start == 0 or not name[start - 1].isalnum() or
                (name[start - 1].islower() and name[start].isupper()))
        right = (end == len(name) or not name[end].isalnum() or name[end].isupper() or
                 (name[end - 1].isdigit() and name[end].isalpha()) or
                 (name[end - 1].isalpha() and name[end].isdigit()))
        if left and right:
            return True
        start = name.find(identifier, start + 1)
    return False


def public_name_problems(contributions, plan, shape_namespace, *, user_instructions=()) -> List[dict]:
    """Check explicit public names, exempting inventory-fixed identities."""
    if not isinstance(plan, Mapping):
        return []
    contributions = list(contributions)
    instructions = [text for text in user_instructions if isinstance(text, str)]
    problems = []
    override = plan.get('internal_identifiers_requested')
    if isinstance(override, str):
        if override.strip() and any(normalized_instruction(override) == normalized_instruction(text)
                                    for text in instructions):
            return []
        available = ('Available user composition instructions (verbatim):\n' + '\n'.join(instructions)
                     if instructions else 'There are no user composition instructions; the default conventions apply')
        problems.append({'code': 'naming_override_unsupported', 'where': 'internal_identifiers_requested',
                         'message': 'The naming override must match one entire user composition instruction. ' + available})
    inventory = composition_inventory(contributions, shape_namespace)
    constraints = {c['key']: c for c in inventory['constraints']}
    properties = {p['handle']: p for c in inventory['constraints'] for p in c['property_shapes']}
    nested = {s['handle']: s for s in inventory['nested_shapes']}
    identifiers = internal_identifiers(contributions, shape_namespace)

    def members(value, lookup):
        return [lookup[x] for x in value if isinstance(x, str) and x in lookup] if isinstance(value, list) else []

    def examine(name, items, where):
        if not isinstance(name, str) or not name.strip():
            return
        iri = _name_iri(name, shape_namespace)
        if any(item.get('fixed_iri') == iri for item in items):
            return
        local = _local(name, shape_namespace)
        for record in identifiers:
            identifier = record['identifier']
            leaks = identifier in local if record['kind'] == 'full' else _token_in(identifier, local)
            if leaks:
                problems.append({'code': 'internal_identifier', 'where': where, 'message':
                                 f"public name {name!r} exposes Text2SHACL's internal identifier {identifier!r} "
                                 f"(constraint {record['constraint']}): the default naming conventions forbid internal "
                                 'identifiers in public Shape names; choose a descriptive name, for example from the '
                                 'target class and the property path, or keep the name only if a user composition '
                                 'instruction explicitly asks for it (internal_identifiers_requested)'})
                break

    entries = plan.get('node_shapes')
    if isinstance(entries, list):
        for i, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                continue
            where = f'node_shapes.{i}'
            examine(entry.get('name'), members(entry.get('constraints'), constraints), where + '.name')
            props = entry.get('property_shapes')
            if isinstance(props, list):
                for j, prop in enumerate(props):
                    if isinstance(prop, Mapping):
                        examine(prop.get('name'), members(prop.get('sources'), properties),
                                f'{where}.property_shapes.{j}.name')
    names = plan.get('shape_names')
    if isinstance(names, Mapping):
        for handle, name in names.items():
            item = nested.get(handle) if isinstance(handle, str) else None
            examine(name, [item] if item else [], f'shape_names.{handle}')
    return problems
