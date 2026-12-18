"""The safety inspection of a SHACL-SPARQL query, in one place.

Every stage that accepts or re-checks a query — the SPARQL generator, the
synthesizers' preflight, the constraint validator and the final document
validator — asks these functions, so they can never disagree on what a query
may contain.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Optional

from rdflib import RDF, XSD, Literal, URIRef, Variable
from text2shacl.runtime import exact_reuse
from text2shacl.text.number_words import MAX_WORD_NUMBER, numeric_tokens, word_numbers
from text2shacl.understanding.grounding.semantic_completion import (
    preflight_algebra, sparql_code, SPARQL_IRI_REF, query_inert, query_scopes,
)
from pyparsing import ParseResults
from rdflib.paths import Path as PropertyPath
from rdflib.plugins.sparql import prepareQuery
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.parserutils import CompValue

# Forms a SHACL-SPARQL SELECT must not contain: updates, remote or graph access,
# and what SHACL's pre-binding of $this rules out (MINUS, VALUES).
SPARQL_FORBIDDEN_FORMS = ("SERVICE", "LOAD", "INSERT", "DELETE", "CLEAR", "CREATE", "DROP", "MOVE", "COPY",
                          "ADD", "WITH", "USING", "GRAPH", "MINUS", "VALUES")
_SPARQL_FORBIDDEN = re.compile(r"\b(" + "|".join(SPARQL_FORBIDDEN_FORMS) + r")\b", re.IGNORECASE)
_SELECTS_THIS = re.compile(r"\s*SELECT\s+(DISTINCT\s+)?\$this\b", re.IGNORECASE)


def _algebra_iris(node, found: set, seen: set) -> set:
    """Every URIRef in a translated query (``seen``: the algebra's shared nodes)."""
    if isinstance(node, URIRef):
        found.add(str(node))
    elif isinstance(node, (PropertyPath, CompValue, dict)):
        if id(node) not in seen:
            seen.add(id(node))
            _algebra_iris(list((vars(node) if isinstance(node, PropertyPath) else node).values()), found, seen)
    elif isinstance(node, (list, tuple, set, frozenset)):
        for value in node:
            _algebra_iris(value, found, seen)
    return found


def inspect_sparql_query(query: str) -> Dict[str, Any]:
    """What a query contains, outside its string literals: the forbidden forms it
    uses, the IRIs it names, whether it is a SELECT projecting $this, and
    whether it writes any prefixed name (``xsd:integer``) instead of a full IRI.

    The IRIs are both its written IRIREFs and, when it parses, every IRI of its
    algebra: rdflib resolves prefixes such as ``schema:`` or ``owl:`` without a
    PREFIX declaration, so the written IRIREFs alone could hide one."""
    code = sparql_code(query)
    forbidden = sorted({m.group(1).upper() for m in _SPARQL_FORBIDDEN.finditer(
        SPARQL_IRI_REF.sub("<>", sparql_code(query, keep_comments=True)))})
    iris = set(SPARQL_IRI_REF.findall(code)) | _algebra_iris_of(query)
    # Outside strings and IRIREFs, a colon can only belong to a prefixed name.
    prefixed = ":" in SPARQL_IRI_REF.sub("<>", code)
    return {"forbidden": forbidden, "iris": sorted(iris), "selects_this": bool(_SELECTS_THIS.match(query)),
            "prefixed_names": prefixed}


def inspection_environment() -> tuple:
    """The exact ambient state a SPARQL inspection reads besides its text — rdflib's default prefix tables (an
    undeclared prefix resolves through them), its custom SPARQL functions, and the decimal context (constant
    expressions are evaluated with it) — as plain values. Part of every exact-reuse key: a changed state is a miss.
    Nothing in Text2SHACL changes any of them; the snapshot makes that an observed fact rather than an assumption."""
    import decimal
    from rdflib import namespace as namespaces
    from rdflib.plugins.sparql import operators
    context = decimal.getcontext()
    return (tuple(sorted((k, str(v)) for k, v in namespaces._NAMESPACE_PREFIXES_CORE.items())),
            tuple(sorted((k, str(v)) for k, v in namespaces._NAMESPACE_PREFIXES_RDFLIB.items())),
            tuple(sorted((str(uri), getattr(f, "__module__", ""), getattr(f, "__qualname__", repr(f)), raw)
                         for uri, (f, raw) in operators._CUSTOM_FUNCTIONS.items())),
            (context.prec, context.rounding, context.Emin, context.Emax, context.capitals, context.clamp,
             tuple(sorted(t.__name__ for t, on in context.traps.items() if on))))


# What rdflib logs while it parses or evaluates (a computation that logged is never stored: a reuse would silence it).
INSPECTION_LOGGERS = ("rdflib",)


def _reuse(kind, query, compute):
    return exact_reuse.reuse(kind, query, compute, environment=inspection_environment(), loggers=INSPECTION_LOGGERS)


def _algebra_iris_of(query) -> frozenset:
    """Every IRI of the query's algebra; empty when it does not parse (an unparseable query is reported by
    ``sparql_parse_error``). Within a run, computed once per exact text (``text2shacl.runtime.exact_reuse``)."""
    def compute():
        try:
            return frozenset(_algebra_iris(prepareQuery(query).algebra, set(), set())), True
        except RecursionError:
            return frozenset(), exact_reuse.STACK  # a failure is never stored
        except Exception:
            return frozenset(), False
    return _reuse("sparql_inspection.algebra_iris", query, compute)


def sparql_parse_error(query: str) -> Optional[str]:
    """None if rdflib parses and prepares the query, else why not. Within a run, a query that parses is parsed
    once per exact text (``text2shacl.runtime.exact_reuse``); a failure is computed every time."""
    def compute():
        try:
            parseQuery(query)
            prepareQuery(query)
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}", exact_reuse.STACK if isinstance(exc, RecursionError) else False
        return None, True
    return _reuse("sparql_inspection.parse_error", query, compute)


# -- what a query's algebra requires -----------------------------------------------------------------------------

# Operators whose sub-pattern every solution must match (a LeftJoin only its left side; a Union, a Minus, an
# OPTIONAL's right side and a FILTER's expression never bind for every solution).
_REQUIRED_PARTS = {"SelectQuery": ("p",), "Distinct": ("p",), "Reduced": ("p",), "Project": ("p",), "Slice": ("p",),
                   "OrderBy": ("p",), "Filter": ("p",), "Extend": ("p",), "ToMultiSet": ("p",),
                   "AggregateJoin": ("p",), "Group": ("p",), "Join": ("p1", "p2"), "LeftJoin": ("p1",)}


def _required_triples(node, found: list) -> list:
    if isinstance(node, CompValue):
        if node.name == "BGP":
            found.extend(node.get("triples") or ())
        for part in _REQUIRED_PARTS.get(node.name, ()):
            _required_triples(node.get(part), found)
    return found


def required_focus_types(query: str) -> set:
    """The classes every solution requires ``$this`` to be typed with (``$this
    rdf:type <C>`` outside OPTIONAL, UNION, MINUS and filters): only focus
    nodes typed exactly so can ever be reported. Empty when the query does not
    parse. Within a run, computed once per exact text (``text2shacl.runtime.exact_reuse``)."""
    def compute():
        try:
            algebra = prepareQuery(query).algebra
        except Exception as exc:
            return frozenset(), exact_reuse.STACK if isinstance(exc, RecursionError) else False
        return frozenset(str(o) for s, p, o in _required_triples(algebra, [])
                         if s == Variable("this") and p == RDF.type and isinstance(o, URIRef)), True
    return set(_reuse("sparql_inspection.required_focus_types", query, compute))


def _aggregates(node, found: list, seen: set) -> list:
    if isinstance(node, CompValue):
        if id(node) in seen:
            return found
        seen.add(id(node))
        if node.name == "Aggregate_Count":
            found.append(node)
        for value in node.values():
            _aggregates(value, found, seen)
    elif isinstance(node, (list, tuple)):
        for value in node:
            _aggregates(value, found, seen)
    return found


def counts_without_distinct(query: str) -> int:
    """How many COUNT aggregates of the query count solutions rather than
    distinct terms (no DISTINCT); 0 when the query does not parse. Within a run, computed once per exact text
    (``text2shacl.runtime.exact_reuse``)."""
    def compute():
        try:
            algebra = prepareQuery(query).algebra
        except Exception as exc:
            return 0, exact_reuse.STACK if isinstance(exc, RecursionError) else False
        return sum(1 for count in _aggregates(algebra, [], set()) if count.get("distinct") != "DISTINCT"), True
    return _reuse("sparql_inspection.counts_without_distinct", query, compute)


# Semantic preflight works on parsed terms and algebra, so strings, datatype
# annotations and property paths cannot be mistaken for executable positions.
def _walk(node):
    yield node
    if isinstance(node, (CompValue, dict)):
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, (list, tuple, ParseResults)):
        for value in node:
            yield from _walk(value)


def _path_terms(path):
    if isinstance(path, URIRef):
        yield str(path)
    elif isinstance(path, PropertyPath):
        for value in vars(path).values():
            if isinstance(value, (list, tuple)):
                for part in value:
                    yield from _path_terms(part)
            else:
                yield from _path_terms(value)


def _accounted(literal, texts, values):
    lexical = str(literal)
    def leaves(value):
        if isinstance(value, dict):
            for child in value.values():
                yield from leaves(child)
        elif isinstance(value, (list, tuple, set)):
            for child in value:
                yield from leaves(child)
        elif value is not None:
            yield str(value)
    supplied = list(leaves(values))
    # A numeric string (a cast's argument, "1"^^xsd:string) is held to the numeric rules: never supplied by part of a
    # number ("-1", "1,000"); an exact supplied string still supplies it.
    numeric_string = literal.datatype not in NUMERIC_DATATYPES and _WHOLE_NUMBER.fullmatch(lexical.strip()) is not None
    if numeric_string and lexical in supplied:
        return True
    if literal.datatype in NUMERIC_DATATYPES or numeric_string:
        # RDFLib normalizes exponent notation. Texts are read with the shared recognizer (number_words.numeric_tokens,
        # B2): whole signed tokens compared by value, so 1e3 == 1000.0 and -5 never supplies +5, "1,000" supplies 1000
        # and no part of it, a date supplies no number; a number word (up to 99) supplies its value. A supplied value
        # is one only as a whole: the digits inside a fact's IRI or a label are no value.
        number = Decimal(lexical.strip())
        whole = number == number.to_integral_value() and 0 <= number <= MAX_WORD_NUMBER
        return any(token == number for text in texts if isinstance(text, str) for token in numeric_tokens(text)) \
            or any(whole and int(number) in word_numbers(text) for text in texts if isinstance(text, str)) \
            or any(_WHOLE_NUMBER.fullmatch(value.strip()) and Decimal(value.strip()) == number for value in supplied)
    if lexical in supplied:
        return True
    pattern = ((r'(?<!\w)' if lexical[:1].isalnum() else '') + re.escape(lexical) +
               (r'(?!\w)' if lexical[-1:].isalnum() else ''))
    return any(re.search(pattern, text) for text in texts if isinstance(text, str))


_NUMBER = r'(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])'
# Every XSD numeric datatype: a typed constant of any of them is a number, held to the same evidence.
NUMERIC_DATATYPES = frozenset(XSD[name] for name in (
    "integer", "decimal", "double", "float", "int", "long", "short", "byte", "nonNegativeInteger", "positiveInteger",
    "negativeInteger", "nonPositiveInteger", "unsignedInt", "unsignedLong", "unsignedShort", "unsignedByte"))
# A sign belongs to a number standing alone; a hyphen after a word or a digit is a separator: "10-20" holds 10 and 20.
_WHOLE_NUMBER = re.compile(r'[+-]?' + _NUMBER)


def _query_literals(node, flags):
    """Literal values, retaining a unary numeric sign instead of counting its operand."""
    if id(node) in flags:
        return
    if isinstance(node, Literal):
        yield node
    elif isinstance(node, (CompValue, dict)):
        if isinstance(node, CompValue) and node.name in ('UnaryMinus', 'UnaryPlus'):
            # A whole chain of signs is folded (-(+1) is -1), for every numeric datatype.
            sign, operand = 1, node
            while isinstance(operand, CompValue) and operand.name in ('UnaryMinus', 'UnaryPlus'):
                sign = -sign if operand.name == 'UnaryMinus' else sign
                operand = operand['expr']
            if isinstance(operand, Literal) and operand.datatype in NUMERIC_DATATYPES:
                value = operand.toPython()
                if not isinstance(value, (Literal, bool)):
                    yield Literal(-value if sign < 0 else value, datatype=operand.datatype)
                    return
        for key, child in node.items():
            if key != '_vars':
                yield from _query_literals(child, flags)
    elif isinstance(node, (list, tuple, ParseResults)):
        for child in node:
            yield from _query_literals(child, flags)


# Inside an expression, polarity is read only through these: AND, OR, ``!``, NOT EXISTS and EXISTS. A comparison nested
# in any other expression — the operand of another comparison (``(x < 100) = false``), IN, a function, an aggregate,
# IF or COALESCE — is not read. Neither is one in a computed binding (BIND, a projection), an OPTIONAL's condition,
# a GROUP BY or an ORDER BY: none of them decides a violation by itself.
_KEEPS_POLARITY = {'ConditionalAndExpression', 'ConditionalOrExpression', 'UnaryNot', 'Builtin_NOTEXISTS', 'Builtin_EXISTS'}
_UNREAD_EXPRESSIONS = {'Extend': ('expr',), 'LeftJoin': ('expr',), 'Group': ('expr',), 'OrderBy': ('expr',),
                       'AggregateJoin': ('A',)}
_TURNED = {'<': '>', '>': '<', '<=': '>=', '>=': '<=', '=': '=', '!=': '!='}


def _constant_number(node):
    """The Decimal of a numeric constant (a unary sign folded in), else None."""
    sign = 1
    while isinstance(node, CompValue) and node.name in ('UnaryMinus', 'UnaryPlus'):
        sign = -sign if node.name == 'UnaryMinus' else sign
        node = node['expr']
    if isinstance(node, Literal) and node.datatype in NUMERIC_DATATYPES:
        value = node.toPython()
        if isinstance(value, (Literal, bool)):
            return None
        try:
            return Decimal(str(value)) * sign
        except (InvalidOperation, ValueError):
            return None
    return None


def query_comparisons(query) -> list:
    """Every comparison of a query that parses between an expression and one numeric constant, as
    ``{"op", "value", "negated", "conjunction"}`` read ``x op value`` (a constant on the left is turned round; ``IN``
    and ``NOT IN`` of numeric constants are ``=`` and ``!=`` to each). ``conjunction``: the AND it is an operand of,
    or None. ``negated``: True
    when an odd number of NOT EXISTS or ``!`` encloses it — there it states what a conforming node satisfies —,
    False when it states the violation itself (a FILTER or HAVING of the query, through AND and OR), None where its
    polarity is not read (``_KEEPS_POLARITY``, ``_UNREAD_EXPRESSIONS``). Empty for a query that does not parse. A
    reader of a closed subset, not of SPARQL semantics."""
    try:
        algebra = preflight_algebra(query)
    except Exception:
        return []
    found = []

    def expression(node, negated, conjunction=None):
        if isinstance(node, (list, tuple, ParseResults)):
            for child in node:
                expression(child, negated, conjunction)
            return
        if not isinstance(node, CompValue):
            return
        if node.name == 'RelationalExpression' and node.get('op') in _TURNED:
            left, right = _constant_number(node.get('expr')), _constant_number(node.get('other'))
            if (left is None) != (right is None):
                op = node['op'] if right is not None else _TURNED[node['op']]
                found.append({'op': op, 'value': right if right is not None else left, 'negated': negated,
                              'conjunction': conjunction})
        elif node.name == 'RelationalExpression' and node.get('op') in ('IN', 'NOT IN'):
            # x IN (3, 4) is x = 3 or x = 4; x NOT IN (3) is x != 3.
            members = node.get('other') if isinstance(node.get('other'), (list, tuple, ParseResults)) else []
            for member in members:
                value = _constant_number(member)
                if value is not None and _constant_number(node.get('expr')) is None:
                    found.append({'op': '=' if node['op'] == 'IN' else '!=', 'value': value, 'negated': negated,
                                  'conjunction': conjunction})
        if node.name in ('Builtin_NOTEXISTS', 'Builtin_EXISTS'):
            flip = node.name == 'Builtin_NOTEXISTS'
            pattern(node.get('graph'), (not negated if flip else negated) if negated is not None else None)
            return
        inner = (not negated if node.name == 'UnaryNot' else negated) if negated is not None and \
            node.name in _KEEPS_POLARITY else None
        # The conjunction a comparison sits in (its operands all hold together); OR and ! start none.
        group = id(node) if node.name == 'ConditionalAndExpression' else \
            conjunction if node.name not in ('ConditionalOrExpression', 'UnaryNot') else None
        for key, child in node.items():
            if key != '_vars':
                expression(child, inner, group)

    def pattern(node, negated):
        if isinstance(node, (list, tuple, ParseResults)):
            for child in node:
                pattern(child, negated)
            return
        if not isinstance(node, CompValue):
            return
        unread = _UNREAD_EXPRESSIONS.get(node.name, ())
        for key, child in node.items():
            if key == '_vars':
                continue
            if node.name == 'Filter' and key == 'expr':
                expression(child, negated)
            elif key in unread:
                expression(child, None)
            else:
                pattern(child, negated)

    pattern(algebra, False)
    return found


# The functions through which a compared value stays the data's own value (a cast or its lexical form).
_VALUE_PRESERVING = ('Builtin_STR',)


def _data_valued(node, data: set) -> bool:
    """Whether an expression IS a value read from the data: a variable a triple pattern binds (or an alias of one),
    or its STR / an XSD cast of it. Any other computation (STRLEN, SUBSTR, arithmetic, an aggregate) is not."""
    if isinstance(node, Variable):
        return node in data
    if isinstance(node, CompValue):
        if node.name in _VALUE_PRESERVING:
            return _data_valued(node.get('arg'), data)
        if node.name == 'Function' and str(node.get('iri', '')).startswith(str(XSD)):
            args = node.get('expr') or []
            return len(args) == 1 and _data_valued(args[0], data)
    return False


def _domain_compared(algebra) -> set:
    """The literal values a query compares DIRECTLY with a value of the data (=, !=, <, <=, >, >=, IN, sameTerm):
    those are domain conditions, whatever an algorithm entails."""
    nodes = list(_walk(algebra))
    data = set()
    for node in nodes:
        if isinstance(node, CompValue) and node.name == 'BGP':
            rows = node.get('triples') or ()
        elif isinstance(node, CompValue) and node.name == 'TriplesBlock':
            rows = [tuple(row[i:i + 3]) for row in node.get('triples') or () for i in range(0, len(row), 3)]
        else:
            continue
        data |= {term for row in rows for term in row if isinstance(term, Variable)}
    changed = True
    while changed:  # an alias (BIND) of a data value is a data value
        changed = False
        for node in nodes:
            if isinstance(node, CompValue) and node.name == 'Extend' and node.get('var') not in data \
                    and _data_valued(node.get('expr'), data):
                data.add(node['var'])
                changed = True
    compared = set()
    for node in nodes:
        if not isinstance(node, CompValue):
            continue
        if node.name == 'RelationalExpression':
            sides = [node.get('expr'), *(node.get('other') if isinstance(node.get('other'), (list, ParseResults))
                                         else [node.get('other')])]
        elif node.name == 'Builtin_sameTerm':
            sides = [node.get('arg1'), node.get('arg2')]
        else:
            continue
        if any(_data_valued(side, data) for side in sides):
            compared |= {_constant_key(side) for side in sides if isinstance(side, Literal)}
    return compared


def _constant_key(literal):
    """A literal as an implementation constant is matched: a number by value, anything else by its lexical form."""
    if literal.datatype in NUMERIC_DATATYPES:
        try:
            return ('number', Decimal(str(literal)))
        except InvalidOperation:
            return ('string', str(literal))
    return ('string', str(literal))


def semantic_query_issues(query, *, accounted_texts=(), accounted_values=(), term_roles=None,
                          implementation_constants=None):
    """Closed semantic preflight failures; parse errors belong to the caller.

    ``implementation_constants``: ``{"numbers": [...], "strings": [...]}`` — the constants an already-fixed
    algorithm entails (``synthesis.implementation_constants``: a CHECK_DIGIT whose requirement names its algorithm).
    Such a constant is accounted for without requirement evidence, except where the query compares it DIRECTLY with
    a value of the data: there it would be a new domain condition, and it needs evidence like any semantic literal."""
    try:
        parsed, algebra = parseQuery(query), preflight_algebra(query)
    except Exception:
        return {}
    implementation = set()
    if implementation_constants:
        implementation = ({('number', Decimal(str(n))) for n in implementation_constants.get('numbers') or ()}
                          | {('string', str(s)) for s in implementation_constants.get('strings') or ()})
        implementation -= _domain_compared(algebra)
    nodes = list(_walk(algebra))
    parsed_nodes = list(_walk(parsed))
    issues = {}
    if query_inert(query):
        issues['query_inert'] = 'query needs a data pattern and a constraint IRI, with no constant filter'
    if any(isinstance(n, CompValue) and n.name in ('Builtin_IRI', 'Builtin_URI') for n in parsed_nodes):
        issues['dynamic_iri'] = 'IRI/URI construction is forbidden'
    # A REGEX flag written as a literal string is no value; a flags expression is visited like any other.
    flags = {id(n.get('flags')) for n in nodes if isinstance(n, CompValue) and n.name == 'Builtin_REGEX'
             and isinstance(n.get('flags'), Literal)}
    unaccounted = set()
    for node in _query_literals(algebra, flags):
        value = node.toPython()
        numeric = node.datatype in NUMERIC_DATATYPES
        # Only an empty or blank string carries no value of its own. Length proves nothing: "g", "o", "l", "d".
        if numeric:
            try:
                if isinstance(value, Literal):
                    raise ValueError('ill-typed numeric literal')
                Decimal(str(node))
                # A number is a value whatever its magnitude: 0, 1, negatives and fractions included, it needs an
                # authorized source — the requirement, a person's or the
                # configuration's value, or the validated meaning's structured values (min_count 1 for "an author").
                needs_evidence = True
            except (TypeError, ValueError, InvalidOperation):
                unaccounted.add(str(node))
                continue
        else:
            needs_evidence = not isinstance(value, bool) and bool(str(node).strip())
        if needs_evidence and not _accounted(node, accounted_texts, accounted_values) \
                and _constant_key(node) not in implementation:
            unaccounted.add(str(node))
    # An explicit LIMIT or OFFSET is a number too: it decides which results (violations) are reported. The
    # implicit defaults (no LIMIT, OFFSET 0) carry no value.
    for node in nodes:
        if isinstance(node, CompValue) and node.name == 'Slice':
            for key, word, implicit in (('length', 'LIMIT', None), ('start', 'OFFSET', 0)):
                count = node.get(key)
                if isinstance(count, int) and count != implicit and not _accounted(
                        Literal(count, datatype=XSD.integer), accounted_texts, accounted_values):
                    unaccounted.add(f'{word} {count}')
    if unaccounted:
        issues['query_literals_accounted'] = 'unaccounted query literals: ' + ', '.join(sorted(unaccounted))
    roles = term_roles or {}
    def role_set(iri):
        value = roles.get(iri, ())
        return {value} if isinstance(value, str) else set(value)
    violations = set()
    for scope in query_scopes(algebra):
        bound, triples = scope['values'], []
        for node in scope['nodes']:
            if isinstance(node, CompValue) and node.name == 'BGP':
                triples.extend(node.get('triples') or ())
            # EXISTS / NOT EXISTS keep their graph pattern in parser form.
            if isinstance(node, CompValue) and node.name == 'TriplesBlock':
                for row in node.get('triples') or ():
                    triples.extend(tuple(row[i:i+3]) for i in range(0, len(row), 3))
        for subject, predicate, obj in triples:
            if isinstance(predicate, Variable) and predicate in scope['literal_results']:
                violations.add(f'?{predicate}')
            predicates = list(bound.get(predicate, ()) if isinstance(predicate, Variable) else _path_terms(predicate))
            for term in predicates:
                if not isinstance(term, URIRef) and type(term) is not str:
                    violations.add(str(term))
                    continue
                known = role_set(str(term))
                if known and not known & {'property', 'object_property', 'datatype_property', 'annotation_property', 'rdf_property'}:
                    violations.add(str(term))
            if str(RDF.type) in {str(term) for term in predicates}:
                for term in (bound.get(obj, ()) if isinstance(obj, Variable) else (obj,) if isinstance(obj, URIRef) else ()):
                    known = role_set(str(term))
                    if known and 'class' not in known:
                        violations.add(str(term))
    if violations:
        issues['term_role_position'] = 'terms used in incompatible positions: ' + ', '.join(sorted(violations))
    return issues
