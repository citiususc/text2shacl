"""Persisted Semantic Grounder steps, verbatim, for the Grounder->IR regression suite.

Each entry is the FINAL GROUND step of one constraint (unit: final Grounder attempt), copied from the run's
trace (``source``: events.jsonl step record + its grounder model_io rows): ``payload`` is the exact INPUT the
model received (the user message of the step's first call), ``replies`` the raw model replies of that step in
order (with the repair feedback Text2SHACL sent), ``output`` / ``outcome`` / ``error`` what Text2SHACL recorded. Generated
once from the recorded regression fixture (never modified); nothing here is hand-edited. Test data only: production
code never reads it (tests/test_grounder_ir_semantics.py checks that).
"""

HISTORY = {'chemrof-12/C2': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 2,
                   'logical_operator': 'IF_THEN',
                   'outcome': 'GROUNDED',
                   'output': {'expression': {'condition': {'kind': 'CARDINALITY',
                                                           'mention_ids': [],
                                                           'min_count': 1,
                                                           'path': {'steps': [{'inverse': False,
                                                                               'mention_id': 'C2.M1',
                                                                               'property_iri': 'https://w3id.org/chemrof/elemental_charge',
                                                                               'supporting_fact_ids': []}]},
                                                           'supporting_fact_ids': []},
                                             'consequence': {'kind': 'LOGICAL',
                                                             'mention_ids': [],
                                                             'operands': [{'datatype': 'INTEGER',
                                                                           'kind': 'VALUE_TYPE',
                                                                           'mention_ids': [],
                                                                           'path': {'steps': [{'inverse': False,
                                                                                               'mention_id': 'C2.M1',
                                                                                               'property_iri': 'https://w3id.org/chemrof/elemental_charge',
                                                                                               'supporting_fact_ids': []}]},
                                                                           'supporting_fact_ids': [],
                                                                           'value_kind': 'DATATYPE'},
                                                                          {'kind': 'COMPARISON',
                                                                           'mention_ids': [],
                                                                           'operator': '>=',
                                                                           'path': {'steps': [{'inverse': False,
                                                                                               'mention_id': 'C2.M1',
                                                                                               'property_iri': 'https://w3id.org/chemrof/elemental_charge',
                                                                                               'supporting_fact_ids': []}]},
                                                                           'right_literal': {'datatype': 'INTEGER',
                                                                                             'lexical_form': '1'},
                                                                           'supporting_fact_ids': []}],
                                                             'operator': 'AND',
                                                             'supporting_fact_ids': []},
                                             'kind': 'IF_THEN',
                                             'mention_ids': [],
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://w3id.org/chemrof/CationState',
                                        'mention_id': 'C2.M2',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'CLASS'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': None,
                              'status': 'GROUNDED'},
                   'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                     'kind': 'Property',
                                                     'labels': ['elemental_charge'],
                                                     'mentions': [{'mention_id': 'C2.M1',
                                                                   'text': 'elemental charge'}],
                                                     'qname': '<https://w3id.org/chemrof/elemental_charge>',
                                                     'ref': 'A1',
                                                     'uri': 'https://w3id.org/chemrof/elemental_charge'},
                                                    {'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': ['CationState'],
                                                     'mentions': [{'mention_id': 'C2.M2', 'text': 'whole number'}],
                                                     'qname': '<https://w3id.org/chemrof/CationState>',
                                                     'ref': 'A2',
                                                     'uri': 'https://w3id.org/chemrof/CationState'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C2',
                                              'logical_operator': 'IF_THEN',
                                              'source_requirement': 'When curating a cation state, which serves as a '
                                                                    'mixin applied to any positively charged atom or '
                                                                    'molecule, the data model is flexible and allows '
                                                                    'for the inclusion of additional properties '
                                                                    'beyond the core definition. Within this record, '
                                                                    'you may specify at most one elemental charge to '
                                                                    'quantify the ion. If this elemental charge is '
                                                                    'provided, it must be expressed as a whole '
                                                                    'number of 1 or greater, accurately reflecting '
                                                                    'the number of protons minus the number of '
                                                                    'electrons in the entity.',
                                              'text': 'If this elemental charge is provided, it must be expressed as '
                                                      'a whole number of 1 or greater, accurately reflecting the '
                                                      'number of protons minus the number of electrons in the '
                                                      'entity.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': ['This mixin is applied on an entity (atom or '
                                                                       'molecule) that is positively char...'],
                                                          'iri': 'https://w3id.org/chemrof/CationState',
                                                          'kind': 'Class',
                                                          'labels': ['CationState'],
                                                          'qname': '<https://w3id.org/chemrof/CationState>',
                                                          'ref': 'A2'},
                                                         {'comments': ['number of protons minus number of electrons'],
                                                          'iri': 'https://w3id.org/chemrof/elemental_charge',
                                                          'kind': 'Property',
                                                          'labels': ['elemental_charge'],
                                                          'qname': '<https://w3id.org/chemrof/elemental_charge>',
                                                          'ref': 'A1'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS', 'ref': 'A2', 'uri': 'https://w3id.org/chemrof/CationState'},
                               'unresolved_mentions': [{'expected_kind': 'CLASS',
                                                        'mention_id': 'C2.M3',
                                                        'text': 'protons'},
                                                       {'expected_kind': 'CLASS',
                                                        'mention_id': 'C2.M4',
                                                        'text': 'electrons'},
                                                       {'expected_kind': 'CLASS',
                                                        'mention_id': 'C2.M5',
                                                        'text': 'entity'}]},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"GROUNDED","expression":{"kind":"IF_THEN","condition":{"kind":"CARDINALITY","path":[{"property":"A1","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":null,"fact_ids":[]},"consequence":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"VALUE_TYPE","path":[{"property":"A1","inverse":false,"fact_ids":[]}],"datatype":"INTEGER","fact_ids":[]},{"kind":"COMPARISON","path":[{"property":"A1","inverse":false,"fact_ids":[]}],"operator":">=","literal":{"text":"1","datatype":"INTEGER"},"fact_ids":[]}],"fact_ids":[]},"fact_ids":[]}}',
                                'retry_kind': None}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c03/cases/chemrof-12/trace/events.jsonl',
                              'model_io_lines': [18],
                              'step_id': 'S000019'}},
 'chemrof-13/C1': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 3,
                   'logical_operator': None,
                   'outcome': 'GROUNDED',
                   'output': {'expression': {'kind': 'LOGICAL',
                                             'mention_ids': [],
                                             'operands': [{'kind': 'CARDINALITY',
                                                           'max_count': 1,
                                                           'mention_ids': [],
                                                           'min_count': 0,
                                                           'path': {'steps': [{'inverse': False,
                                                                               'mention_id': 'C1.M2',
                                                                               'property_iri': 'https://w3id.org/chemrof/elemental_charge',
                                                                               'supporting_fact_ids': []}]},
                                                           'supporting_fact_ids': []},
                                                          {'datatype': 'INTEGER',
                                                           'kind': 'VALUE_TYPE',
                                                           'mention_ids': [],
                                                           'path': {'steps': [{'inverse': False,
                                                                               'mention_id': 'C1.M2',
                                                                               'property_iri': 'https://w3id.org/chemrof/elemental_charge',
                                                                               'supporting_fact_ids': []}]},
                                                           'supporting_fact_ids': [],
                                                           'value_kind': 'DATATYPE'}],
                                             'operator': 'AND',
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://w3id.org/chemrof/Charged',
                                        'mention_id': 'C1.M1',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'CLASS'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': None,
                              'status': 'GROUNDED'},
                   'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': ['Charged'],
                                                     'mentions': [{'mention_id': 'C1.M1', 'text': 'structure'}],
                                                     'qname': '<https://w3id.org/chemrof/Charged>',
                                                     'ref': 'A1',
                                                     'uri': 'https://w3id.org/chemrof/Charged'},
                                                    {'entity_types': ['rdf_property'],
                                                     'kind': 'Property',
                                                     'labels': ['elemental_charge'],
                                                     'mentions': [{'mention_id': 'C1.M2',
                                                                   'text': 'elemental charge'}],
                                                     'qname': '<https://w3id.org/chemrof/elemental_charge>',
                                                     'ref': 'A2',
                                                     'uri': 'https://w3id.org/chemrof/elemental_charge'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C1',
                                              'logical_operator': None,
                                              'source_requirement': 'When curating a charged entity, which applies '
                                                                    'to any chemical structure carrying either a '
                                                                    'positive or negative charge, the data model is '
                                                                    'flexible and allows for the inclusion of '
                                                                    'supplementary properties beyond the core '
                                                                    'requirements. Within this structure, you may '
                                                                    'specify at most one elemental charge. If this '
                                                                    'property is included, it must be recorded as a '
                                                                    'whole number integer that represents the net '
                                                                    'difference calculated by subtracting the number '
                                                                    'of electrons from the number of protons.',
                                              'text': 'Within this structure, you may specify at most one elemental '
                                                      'charge.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': ['Applies to entities that are charged, either '
                                                                       'positive or negative'],
                                                          'iri': 'https://w3id.org/chemrof/Charged',
                                                          'kind': 'Class',
                                                          'labels': ['Charged'],
                                                          'qname': '<https://w3id.org/chemrof/Charged>',
                                                          'ref': 'A1'},
                                                         {'comments': ['number of protons minus number of electrons'],
                                                          'iri': 'https://w3id.org/chemrof/elemental_charge',
                                                          'kind': 'Property',
                                                          'labels': ['elemental_charge'],
                                                          'qname': '<https://w3id.org/chemrof/elemental_charge>',
                                                          'ref': 'A2'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS', 'ref': 'A1', 'uri': 'https://w3id.org/chemrof/Charged'}},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":0,"max_count":1},{"kind":"VALUE_TYPE","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"datatype":"INTEGER"}]}}',
                                'retry_kind': None}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c04/cases/chemrof-13/trace/events.jsonl',
                              'model_io_lines': [18],
                              'step_id': 'S000023'}},
 'chemrof-13/C2': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                   'ground_steps': 1,
                   'logical_operator': 'IF_THEN',
                   'outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                   'output': {'expression': {'condition_text': 'If this property is included then it must be '
                                                               'recorded as a whole number integer representing the '
                                                               'net difference (protons minus electrons).',
                                             'kind': 'COMPLEX_CONDITION',
                                             'mention_ids': ['C2.M1'],
                                             'mentioned_entities': [],
                                             'mentioned_properties': ['https://w3id.org/chemrof/elemental_charge'],
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://w3id.org/chemrof/elemental_charge',
                                        'mention_id': 'C2.M1',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'SUBJECTS_OF'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': {'detail': 'The IF condition requires checking presence of the property, '
                                                   'which cannot be expressed with the allowed terms and path '
                                                   'syntax.',
                                         'reason_code': 'unsupported_semantics'},
                              'status': 'DIRECT_SYNTHESIS_REQUIRED'},
                   'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                     'kind': 'Property',
                                                     'labels': ['elemental_charge'],
                                                     'mentions': [{'mention_id': 'C2.M1', 'text': 'property'}],
                                                     'qname': '<https://w3id.org/chemrof/elemental_charge>',
                                                     'ref': 'A1',
                                                     'uri': 'https://w3id.org/chemrof/elemental_charge'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C2',
                                              'logical_operator': 'IF_THEN',
                                              'source_requirement': 'When curating a charged entity, which applies '
                                                                    'to any chemical structure carrying either a '
                                                                    'positive or negative charge, the data model is '
                                                                    'flexible and allows for the inclusion of '
                                                                    'supplementary properties beyond the core '
                                                                    'requirements. Within this structure, you may '
                                                                    'specify at most one elemental charge. If this '
                                                                    'property is included, it must be recorded as a '
                                                                    'whole number integer that represents the net '
                                                                    'difference calculated by subtracting the number '
                                                                    'of electrons from the number of protons.',
                                              'text': 'If this property is included, it must be recorded as a whole '
                                                      'number integer that represents the net difference calculated '
                                                      'by subtracting the number of electrons from the number of '
                                                      'protons.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': ['number of protons minus number of electrons'],
                                                          'iri': 'https://w3id.org/chemrof/elemental_charge',
                                                          'kind': 'Property',
                                                          'labels': ['elemental_charge'],
                                                          'qname': '<https://w3id.org/chemrof/elemental_charge>',
                                                          'ref': 'A1'},
                                                         {'comments': ['Applies to entities that are charged, either '
                                                                       'positive or negative'],
                                                          'iri': 'https://w3id.org/chemrof/Charged',
                                                          'kind': 'Class',
                                                          'labels': ['Charged'],
                                                          'qname': '<https://w3id.org/chemrof/Charged>',
                                                          'ref': 'X1'}],
                                            'facts': []},
                               'focus': {'kind': 'SUBJECTS_OF',
                                         'ref': 'A1',
                                         'uri': 'https://w3id.org/chemrof/elemental_charge'},
                               'unresolved_mentions': [{'expected_kind': 'CLASS',
                                                        'mention_id': 'C2.M2',
                                                        'text': 'whole number integer'},
                                                       {'expected_kind': 'CLASS',
                                                        'mention_id': 'C2.M3',
                                                        'text': 'net difference'},
                                                       {'expected_kind': 'CLASS',
                                                        'mention_id': 'C2.M4',
                                                        'text': 'electrons'},
                                                       {'expected_kind': 'CLASS',
                                                        'mention_id': 'C2.M5',
                                                        'text': 'protons'}]},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"GROUNDED","expression":{"kind":"IF_THEN","condition":{"kind":"CARDINALITY","path":[],"min_count":1,"max_count":null},"consequence":{"kind":"VALUE_TYPE","path":[],"datatype":"INTEGER"}}}',
                                'retry_kind': None},
                               {'feedback': 'Your previous reply could not be used: expression.condition: a path is '
                                            'a non-empty list of steps\n'
                                            'Reply again with ONLY the JSON object described above, without markdown '
                                            'fences or commentary.',
                                'reply': '{"status":"DIRECT_SYNTHESIS_REQUIRED","reason_code":"unsupported_semantics","detail":"The '
                                         'IF condition requires checking presence of the property, which cannot be '
                                         'expressed with the allowed terms and path '
                                         'syntax.","expression":{"kind":"COMPLEX_CONDITION","condition":"If this '
                                         'property is included then it must be recorded as a whole number integer '
                                         'representing the net difference (protons minus '
                                         'electrons).","mentioned_properties":["A1"],"mentioned_entities":[],"values":[]}}',
                                'retry_kind': 'repair'}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c04/cases/chemrof-13/trace/events.jsonl',
                              'model_io_lines': [12, 13],
                              'step_id': 'S000011'}},
 'chemrof-15/C12': {'error': {'message': "expression: the pattern '^c.*' is not written in the constraint",
                              'scope': 'CONSTRAINT',
                              'type': 'invalid_literal'},
                    'final_context_attempt': False,
                    'first_outcome': 'SEMANTIC_GAP',
                    'ground_steps': 2,
                    'logical_operator': None,
                    'outcome': 'operational_failure',
                    'output': {'expression': None,
                               'focus': None,
                               'gaps': None,
                               'immaterial_mentions': None,
                               'reason': None,
                               'status': None},
                    'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                      'kind': 'Property',
                                                      'labels': ['inchi_atom_connections_sublayer'],
                                                      'mentions': [{'mention_id': 'C12.M1',
                                                                    'text': 'InChI atom connections sublayer'}],
                                                      'qname': '<https://w3id.org/chemrof/inchi_atom_connections_sublayer>',
                                                      'ref': 'A1',
                                                      'uri': 'https://w3id.org/chemrof/inchi_atom_connections_sublayer'}],
                                'configured_properties': [],
                                'constraint': {'constraint_id': 'C12',
                                               'logical_operator': None,
                                               'source_requirement': 'When curating a chemical mixture, defined as a '
                                                                     'polyatomic entity consisting of two or more '
                                                                     'weakly bound parts with known or unknown '
                                                                     'stoichiometry, the data model enforces '
                                                                     'specific rules while remaining open to '
                                                                     'additional properties. Every chemical mixture '
                                                                     'must specify exactly one string-based '
                                                                     'identifier. It may include at most one '
                                                                     'standard string-based name, such as nickel or '
                                                                     'carbon-16, as well as a single string '
                                                                     'representing its IUPAC name. The mixture can '
                                                                     'be categorized under at most one general type '
                                                                     'and may define a single hierarchical '
                                                                     'relationship to an ontology class, formatted '
                                                                     'as an internal nested record, to indicate '
                                                                     'whether it is a subtype of a broader grouping '
                                                                     'or classified by a specific element. '
                                                                     'Additionally, it can specify at most one '
                                                                     'chemical role, which must also be structured '
                                                                     'as an internal nested record. To describe its '
                                                                     'composition, the record allows for a single '
                                                                     'empirical formula where numbers denote the '
                                                                     'relative proportion of atoms, such as CH2O for '
                                                                     'glucose. It may include SMILES strings, which '
                                                                     'provide an encoding of the molecular graph '
                                                                     'without chiral or isotopic information. For '
                                                                     'standardized representation, the mixture can '
                                                                     'have at most one overall InChI string. This '
                                                                     'can be further detailed by a single InChI '
                                                                     'chemical sublayer representing the main '
                                                                     'chemical formula, which must strictly consist '
                                                                     'of uppercase letters, numbers, and periods. It '
                                                                     'may also feature at most one InChI atom '
                                                                     'connections sublayer to describe how '
                                                                     'non-hydrogen atoms are bonded in sequence, '
                                                                     'which must always begin with the lowercase '
                                                                     'letter c. Finally, a single boolean value can '
                                                                     'be provided to indicate whether the chemical '
                                                                     'mixture is a radical.',
                                               'text': 'The InChI atom connections sublayer must always begin with '
                                                       'the lowercase letter c.'},
                                'domain_context': None,
                                'evidence': {'entities': [{'comments': ['The atoms in the chemical formula (except '
                                                                        'for hydrogens) are numbered in sequ...'],
                                                           'iri': 'https://w3id.org/chemrof/inchi_atom_connections_sublayer',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_atom_connections_sublayer'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_atom_connections_sublayer>',
                                                           'ref': 'A1'},
                                                          {'comments': ['A polyatomic entity that consists of two or '
                                                                        'more parts that are weakly bound,...'],
                                                           'iri': 'https://w3id.org/chemrof/ChemicalMixture',
                                                           'kind': 'Class',
                                                           'labels': ['ChemicalMixture'],
                                                           'qname': '<https://w3id.org/chemrof/ChemicalMixture>',
                                                           'ref': 'X1'},
                                                          {'comments': ['A characteristic of a chemical entity that '
                                                                        'is realized under particular condi...'],
                                                           'iri': 'https://w3id.org/chemrof/ChemicalRole',
                                                           'kind': 'Class',
                                                           'labels': ['ChemicalRole'],
                                                           'qname': '<https://w3id.org/chemrof/ChemicalRole>',
                                                           'ref': 'X2'},
                                                          {'comments': ['A chemical formula where numbers denote '
                                                                        'relative proportion of atoms'],
                                                           'iri': 'https://w3id.org/chemrof/empirical_formula',
                                                           'kind': 'Property',
                                                           'labels': ['empirical_formula'],
                                                           'qname': '<https://w3id.org/chemrof/empirical_formula>',
                                                           'ref': 'X3'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/has_chemical_role',
                                                           'kind': 'Property',
                                                           'labels': ['has_chemical_role'],
                                                           'qname': '<https://w3id.org/chemrof/has_chemical_role>',
                                                           'ref': 'X4'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/id',
                                                           'kind': 'Property',
                                                           'labels': ['id'],
                                                           'qname': '<https://w3id.org/chemrof/id>',
                                                           'ref': 'X5'},
                                                          {'comments': ['The part of an InChI string that represents '
                                                                        'the chemical formula, occurring a...'],
                                                           'iri': 'https://w3id.org/chemrof/inchi_chemical_sublayer',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_chemical_sublayer'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_chemical_sublayer>',
                                                           'ref': 'X6'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/inchi_string',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_string'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_string>',
                                                           'ref': 'X7'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/is_radical',
                                                           'kind': 'Property',
                                                           'labels': ['is_radical'],
                                                           'qname': '<https://w3id.org/chemrof/is_radical>',
                                                           'ref': 'X8'},
                                                          {'comments': ['Holds between C and P if C owl:subClassOf '
                                                                        'P'],
                                                           'iri': 'https://w3id.org/chemrof/owl_subclass_of',
                                                           'kind': 'Property',
                                                           'labels': ['owl_subclass_of'],
                                                           'qname': '<https://w3id.org/chemrof/owl_subclass_of>',
                                                           'ref': 'X9'},
                                                          {'comments': ['A string encoding of a molecular graph, no '
                                                                        'chiral or isotopic information'],
                                                           'iri': 'https://w3id.org/chemrof/smiles_string',
                                                           'kind': 'Property',
                                                           'labels': ['smiles_string'],
                                                           'qname': '<https://w3id.org/chemrof/smiles_string>',
                                                           'ref': 'X10'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/type',
                                                           'kind': 'Property',
                                                           'labels': ['type'],
                                                           'qname': '<https://w3id.org/chemrof/type>',
                                                           'ref': 'X11'}],
                                             'facts': []},
                                'focus': {'kind': 'SUBJECTS_OF',
                                          'ref': 'A1',
                                          'uri': 'https://w3id.org/chemrof/inchi_atom_connections_sublayer'}},
                    'replies': [{'feedback': None,
                                 'reply': '{"status":"GROUNDED","expression":{"kind":"STRING_FORM","path":[],"pattern":"^c.*"}}',
                                 'retry_kind': None},
                                {'feedback': 'Your previous reply could not be used: expression: a path is a '
                                             'non-empty list of steps\n'
                                             'Reply again with ONLY the JSON object described above, without '
                                             'markdown fences or commentary.',
                                 'reply': '{"status":"GROUNDED","expression":{"kind":"STRING_FORM","path":[{"property":"A1","inverse":false,"fact_ids":[]}],"pattern":"^c.*"}}',
                                 'retry_kind': 'repair'}],
                    'source': {'file': 'experiments/point12/expanded/runs/nl2-c01/cases/chemrof-15/trace/events.jsonl',
                               'model_io_lines': [101, 102],
                               'step_id': 'S000125'}},
 'chemrof-15/C13': {'error': None,
                    'final_context_attempt': False,
                    'first_outcome': 'SEMANTIC_GAP',
                    'ground_steps': 2,
                    'logical_operator': None,
                    'outcome': 'GROUNDED',
                    'output': {'expression': {'kind': 'LOGICAL',
                                              'mention_ids': [],
                                              'operands': [{'kind': 'CARDINALITY',
                                                            'max_count': 1,
                                                            'mention_ids': [],
                                                            'min_count': 0,
                                                            'path': {'steps': [{'inverse': False,
                                                                                'mention_id': 'C13.M1',
                                                                                'property_iri': 'https://w3id.org/chemrof/is_radical',
                                                                                'supporting_fact_ids': []}]},
                                                            'supporting_fact_ids': []},
                                                           {'datatype': 'BOOLEAN',
                                                            'kind': 'VALUE_TYPE',
                                                            'mention_ids': [],
                                                            'path': {'steps': [{'inverse': False,
                                                                                'mention_id': 'C13.M1',
                                                                                'property_iri': 'https://w3id.org/chemrof/is_radical',
                                                                                'supporting_fact_ids': []}]},
                                                            'supporting_fact_ids': [],
                                                            'value_kind': 'DATATYPE'}],
                                              'operator': 'AND',
                                              'supporting_fact_ids': []},
                               'focus': {'entity_iri': 'https://w3id.org/chemrof/ChemicalMixture',
                                         'mention_id': 'C13.M2',
                                         'origin': 'EXPLICIT_MENTION',
                                         'supporting_fact_ids': [],
                                         'target_kind': 'CLASS'},
                               'gaps': None,
                               'immaterial_mentions': None,
                               'reason': None,
                               'status': 'GROUNDED'},
                    'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                      'kind': 'Property',
                                                      'labels': ['is_radical'],
                                                      'mentions': [{'mention_id': 'C13.M1', 'text': 'boolean value'}],
                                                      'qname': '<https://w3id.org/chemrof/is_radical>',
                                                      'ref': 'A1',
                                                      'uri': 'https://w3id.org/chemrof/is_radical'},
                                                     {'entity_types': ['class'],
                                                      'kind': 'Class',
                                                      'labels': ['ChemicalMixture'],
                                                      'mentions': [{'mention_id': 'C13.M2',
                                                                    'text': 'chemical mixture'}],
                                                      'qname': '<https://w3id.org/chemrof/ChemicalMixture>',
                                                      'ref': 'A2',
                                                      'uri': 'https://w3id.org/chemrof/ChemicalMixture'}],
                                'configured_properties': [],
                                'constraint': {'constraint_id': 'C13',
                                               'logical_operator': None,
                                               'source_requirement': 'When curating a chemical mixture, defined as a '
                                                                     'polyatomic entity consisting of two or more '
                                                                     'weakly bound parts with known or unknown '
                                                                     'stoichiometry, the data model enforces '
                                                                     'specific rules while remaining open to '
                                                                     'additional properties. Every chemical mixture '
                                                                     'must specify exactly one string-based '
                                                                     'identifier. It may include at most one '
                                                                     'standard string-based name, such as nickel or '
                                                                     'carbon-16, as well as a single string '
                                                                     'representing its IUPAC name. The mixture can '
                                                                     'be categorized under at most one general type '
                                                                     'and may define a single hierarchical '
                                                                     'relationship to an ontology class, formatted '
                                                                     'as an internal nested record, to indicate '
                                                                     'whether it is a subtype of a broader grouping '
                                                                     'or classified by a specific element. '
                                                                     'Additionally, it can specify at most one '
                                                                     'chemical role, which must also be structured '
                                                                     'as an internal nested record. To describe its '
                                                                     'composition, the record allows for a single '
                                                                     'empirical formula where numbers denote the '
                                                                     'relative proportion of atoms, such as CH2O for '
                                                                     'glucose. It may include SMILES strings, which '
                                                                     'provide an encoding of the molecular graph '
                                                                     'without chiral or isotopic information. For '
                                                                     'standardized representation, the mixture can '
                                                                     'have at most one overall InChI string. This '
                                                                     'can be further detailed by a single InChI '
                                                                     'chemical sublayer representing the main '
                                                                     'chemical formula, which must strictly consist '
                                                                     'of uppercase letters, numbers, and periods. It '
                                                                     'may also feature at most one InChI atom '
                                                                     'connections sublayer to describe how '
                                                                     'non-hydrogen atoms are bonded in sequence, '
                                                                     'which must always begin with the lowercase '
                                                                     'letter c. Finally, a single boolean value can '
                                                                     'be provided to indicate whether the chemical '
                                                                     'mixture is a radical.',
                                               'text': 'A single boolean value can be provided to indicate whether '
                                                       'the chemical mixture is a radical.'},
                                'domain_context': None,
                                'evidence': {'entities': [{'comments': ['A polyatomic entity that consists of two or '
                                                                        'more parts that are weakly bound,...'],
                                                           'iri': 'https://w3id.org/chemrof/ChemicalMixture',
                                                           'kind': 'Class',
                                                           'labels': ['ChemicalMixture'],
                                                           'qname': '<https://w3id.org/chemrof/ChemicalMixture>',
                                                           'ref': 'A2'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/is_radical',
                                                           'kind': 'Property',
                                                           'labels': ['is_radical'],
                                                           'qname': '<https://w3id.org/chemrof/is_radical>',
                                                           'ref': 'A1'},
                                                          {'comments': ['A characteristic of a chemical entity that '
                                                                        'is realized under particular condi...'],
                                                           'iri': 'https://w3id.org/chemrof/ChemicalRole',
                                                           'kind': 'Class',
                                                           'labels': ['ChemicalRole'],
                                                           'qname': '<https://w3id.org/chemrof/ChemicalRole>',
                                                           'ref': 'X1'},
                                                          {'comments': ['A chemical formula where numbers denote '
                                                                        'relative proportion of atoms'],
                                                           'iri': 'https://w3id.org/chemrof/empirical_formula',
                                                           'kind': 'Property',
                                                           'labels': ['empirical_formula'],
                                                           'qname': '<https://w3id.org/chemrof/empirical_formula>',
                                                           'ref': 'X2'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/has_chemical_role',
                                                           'kind': 'Property',
                                                           'labels': ['has_chemical_role'],
                                                           'qname': '<https://w3id.org/chemrof/has_chemical_role>',
                                                           'ref': 'X3'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/id',
                                                           'kind': 'Property',
                                                           'labels': ['id'],
                                                           'qname': '<https://w3id.org/chemrof/id>',
                                                           'ref': 'X4'},
                                                          {'comments': ['The atoms in the chemical formula (except '
                                                                        'for hydrogens) are numbered in sequ...'],
                                                           'iri': 'https://w3id.org/chemrof/inchi_atom_connections_sublayer',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_atom_connections_sublayer'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_atom_connections_sublayer>',
                                                           'ref': 'X5'},
                                                          {'comments': ['The part of an InChI string that represents '
                                                                        'the chemical formula, occurring a...'],
                                                           'iri': 'https://w3id.org/chemrof/inchi_chemical_sublayer',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_chemical_sublayer'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_chemical_sublayer>',
                                                           'ref': 'X6'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/inchi_string',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_string'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_string>',
                                                           'ref': 'X7'},
                                                          {'comments': ['Holds between C and P if C owl:subClassOf '
                                                                        'P'],
                                                           'iri': 'https://w3id.org/chemrof/owl_subclass_of',
                                                           'kind': 'Property',
                                                           'labels': ['owl_subclass_of'],
                                                           'qname': '<https://w3id.org/chemrof/owl_subclass_of>',
                                                           'ref': 'X8'},
                                                          {'comments': ['A string encoding of a molecular graph, no '
                                                                        'chiral or isotopic information'],
                                                           'iri': 'https://w3id.org/chemrof/smiles_string',
                                                           'kind': 'Property',
                                                           'labels': ['smiles_string'],
                                                           'qname': '<https://w3id.org/chemrof/smiles_string>',
                                                           'ref': 'X9'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/type',
                                                           'kind': 'Property',
                                                           'labels': ['type'],
                                                           'qname': '<https://w3id.org/chemrof/type>',
                                                           'ref': 'X10'}],
                                             'facts': []},
                                'focus': {'kind': 'CLASS',
                                          'ref': 'A2',
                                          'uri': 'https://w3id.org/chemrof/ChemicalMixture'},
                                'unresolved_mentions': [{'expected_kind': 'CLASS',
                                                         'mention_id': 'C13.M3',
                                                         'text': 'radical'}]},
                    'replies': [{'feedback': None,
                                 'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A1","inverse":false}],"min_count":0,"max_count":1},{"kind":"VALUE_TYPE","path":[{"property":"A1","inverse":false}],"datatype":"BOOLEAN"}]}}',
                                 'retry_kind': None}],
                    'source': {'file': 'experiments/point12/expanded/runs/nl2-c01/cases/chemrof-15/trace/events.jsonl',
                               'model_io_lines': [103],
                               'step_id': 'S000126'}},
 'chemrof-16/C5': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 3,
                   'logical_operator': None,
                   'outcome': 'GROUNDED',
                   'output': {'expression': {'kind': 'CARDINALITY',
                                             'max_count': 0,
                                             'mention_ids': [],
                                             'min_count': 0,
                                             'path': {'steps': [{'inverse': False,
                                                                 'mention_id': 'C5.M2',
                                                                 'property_iri': 'https://w3id.org/chemrof/id',
                                                                 'supporting_fact_ids': []}]},
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://w3id.org/chemrof/MoleculeGroupingClass',
                                        'mention_id': 'C5.M1',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'CLASS'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': None,
                              'status': 'GROUNDED'},
                   'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': ['MoleculeGroupingClass'],
                                                     'mentions': [{'mention_id': 'C5.M1', 'text': 'data model'},
                                                                  {'mention_id': 'C5.M3',
                                                                   'text': 'standard system types'}],
                                                     'qname': '<https://w3id.org/chemrof/MoleculeGroupingClass>',
                                                     'ref': 'A1',
                                                     'uri': 'https://w3id.org/chemrof/MoleculeGroupingClass'},
                                                    {'entity_types': ['rdf_property'],
                                                     'kind': 'Property',
                                                     'labels': ['id'],
                                                     'mentions': [{'mention_id': 'C5.M2',
                                                                   'text': 'outside properties'}],
                                                     'qname': '<https://w3id.org/chemrof/id>',
                                                     'ref': 'A2',
                                                     'uri': 'https://w3id.org/chemrof/id'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C5',
                                              'logical_operator': None,
                                              'source_requirement': 'When curating a chemical salt by anion, which '
                                                                    'serves as a grouping class for chemical salts '
                                                                    'named by their anionic constituent, the data '
                                                                    'model is strictly closed, meaning no outside '
                                                                    'properties are permitted other than standard '
                                                                    'system types. Every record must specify exactly '
                                                                    'one string-based identifier. Optionally, the '
                                                                    'record may include a single text-based name for '
                                                                    'the chemical entity, alongside at most one '
                                                                    'anionic component and at most one cationic '
                                                                    'component, both recorded as strings. To capture '
                                                                    'hierarchical relationships, the salt can be '
                                                                    'categorized under at most one overarching '
                                                                    'class, formatted as an internal nested record, '
                                                                    'which dictates how this entity relates to '
                                                                    'broader metaclass groupings or specific '
                                                                    'countable species. Additionally, the salt can '
                                                                    'be designated as a subtype of broader molecule '
                                                                    'grouping classes using a direct link to '
                                                                    'establish arbitrarily deep hierarchies, '
                                                                    'provided this connection strictly links two '
                                                                    'grouping classes together.',
                                              'text': 'The data model must not contain any outside properties other '
                                                      'than standard system types.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': ['A grouping class that classifies molecules'],
                                                          'iri': 'https://w3id.org/chemrof/MoleculeGroupingClass',
                                                          'kind': 'Class',
                                                          'labels': ['MoleculeGroupingClass'],
                                                          'qname': '<https://w3id.org/chemrof/MoleculeGroupingClass>',
                                                          'ref': 'A1'},
                                                         {'comments': [],
                                                          'iri': 'https://w3id.org/chemrof/id',
                                                          'kind': 'Property',
                                                          'labels': ['id'],
                                                          'qname': '<https://w3id.org/chemrof/id>',
                                                          'ref': 'A2'},
                                                         {'comments': ['A grouping class for a chemical salt named '
                                                                       'by anion'],
                                                          'iri': 'https://w3id.org/chemrof/ChemicalSaltByAnion',
                                                          'kind': 'Class',
                                                          'labels': ['ChemicalSaltByAnion'],
                                                          'qname': '<https://w3id.org/chemrof/ChemicalSaltByAnion>',
                                                          'ref': 'X1'},
                                                         {'comments': [],
                                                          'iri': 'https://w3id.org/chemrof/has_anionic_component',
                                                          'kind': 'Property',
                                                          'labels': ['has_anionic_component'],
                                                          'qname': '<https://w3id.org/chemrof/has_anionic_component>',
                                                          'ref': 'X2'},
                                                         {'comments': [],
                                                          'iri': 'https://w3id.org/chemrof/has_cationic_component',
                                                          'kind': 'Property',
                                                          'labels': ['has_cationic_component'],
                                                          'qname': '<https://w3id.org/chemrof/has_cationic_component>',
                                                          'ref': 'X3'},
                                                         {'comments': ['Holds between C and P if C owl:subClassOf P'],
                                                          'iri': 'https://w3id.org/chemrof/owl_subclass_of',
                                                          'kind': 'Property',
                                                          'labels': ['owl_subclass_of'],
                                                          'qname': '<https://w3id.org/chemrof/owl_subclass_of>',
                                                          'ref': 'X4'},
                                                         {'comments': ['A subtype_of relationship holds between C '
                                                                       'and P if C is a more specialized fo...'],
                                                          'iri': 'https://w3id.org/chemrof/subtype_of',
                                                          'kind': 'Property',
                                                          'labels': ['subtype_of'],
                                                          'qname': '<https://w3id.org/chemrof/subtype_of>',
                                                          'ref': 'X5'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS',
                                         'ref': 'A1',
                                         'uri': 'https://w3id.org/chemrof/MoleculeGroupingClass'}},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"GROUNDED","expression":{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":0,"max_count":0}}',
                                'retry_kind': None}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c05/cases/chemrof-16/trace/events.jsonl',
                              'model_io_lines': [100],
                              'step_id': 'S000134'}},
 'chemrof-24/C1': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 3,
                   'logical_operator': None,
                   'outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                   'output': {'expression': {'condition_text': 'no properties (A2) may be present on a '
                                                               'ChiralityCenter (A1) except standard system type '
                                                               'declarations',
                                             'kind': 'COMPLEX_CONDITION',
                                             'mention_ids': ['C1.M2'],
                                             'mentioned_entities': [],
                                             'mentioned_properties': ['http://www.w3.org/1999/02/22-rdf-syntax-ns#value'],
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://w3id.org/chemrof/ChiralityCenter',
                                        'mention_id': 'C1.M1',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'CLASS'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': {'detail': 'The constraint requires a closed‑world rule on properties with '
                                                   'an exception that cannot be expressed with the authorized terms.',
                                         'reason_code': 'unsupported_semantics'},
                              'status': 'DIRECT_SYNTHESIS_REQUIRED'},
                   'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': ['ChiralityCenter'],
                                                     'mentions': [{'mention_id': 'C1.M1', 'text': 'record'},
                                                                  {'mention_id': 'C1.M3', 'text': 'description'}],
                                                     'qname': '<https://w3id.org/chemrof/ChiralityCenter>',
                                                     'ref': 'A1',
                                                     'uri': 'https://w3id.org/chemrof/ChiralityCenter'},
                                                    {'entity_types': ['rdf_property'],
                                                     'kind': 'Unknown',
                                                     'labels': [],
                                                     'mentions': [{'mention_id': 'C1.M2', 'text': 'properties'}],
                                                     'qname': '<http://www.w3.org/1999/02/22-rdf-syntax-ns#value>',
                                                     'ref': 'A2',
                                                     'uri': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#value'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C1',
                                              'logical_operator': None,
                                              'source_requirement': 'When curating a chirality center, which '
                                                                    'represents a stereocenter consisting of an atom '
                                                                    'holding a set of ligands in a spatial '
                                                                    'arrangement that is not superimposable on its '
                                                                    'mirror image, the data model is strictly '
                                                                    'controlled. To maintain data integrity, this '
                                                                    'record is completely closed, meaning no outside '
                                                                    'or unapproved properties are allowed to be '
                                                                    'added to the description, with the only '
                                                                    'exception being standard system type '
                                                                    'declarations.',
                                              'text': 'This record is completely closed, meaning no outside or '
                                                      'unapproved properties are allowed to be added to the '
                                                      'description, with the only exception being standard system '
                                                      'type declarations.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': [],
                                                          'iri': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#value',
                                                          'kind': 'Unknown',
                                                          'labels': [],
                                                          'qname': '<http://www.w3.org/1999/02/22-rdf-syntax-ns#value>',
                                                          'ref': 'A2'},
                                                         {'comments': ['a stereocenter consisting of an atom holding '
                                                                       'a set of ligands (atoms or group...'],
                                                          'iri': 'https://w3id.org/chemrof/ChiralityCenter',
                                                          'kind': 'Class',
                                                          'labels': ['ChiralityCenter'],
                                                          'qname': '<https://w3id.org/chemrof/ChiralityCenter>',
                                                          'ref': 'A1'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS',
                                         'ref': 'A1',
                                         'uri': 'https://w3id.org/chemrof/ChiralityCenter'},
                               'unresolved_mentions': [{'expected_kind': 'CLASS',
                                                        'mention_id': 'C1.M4',
                                                        'text': 'standard system type declarations'}]},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"DIRECT_SYNTHESIS_REQUIRED","reason_code":"unsupported_semantics","detail":"The '
                                         'constraint requires a closed‑world rule on properties with an exception '
                                         'that cannot be expressed with the authorized '
                                         'terms.","expression":{"kind":"COMPLEX_CONDITION","condition":"no '
                                         'properties (A2) may be present on a ChiralityCenter (A1) except standard '
                                         'system type '
                                         'declarations","mentioned_properties":["A2"],"mentioned_entities":[],"values":[]}}',
                                'retry_kind': None}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c10/cases/chemrof-24/trace/events.jsonl',
                              'model_io_lines': [12],
                              'step_id': 'S000024'}},
 'chemrof-30/C1': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 3,
                   'logical_operator': 'IF_THEN',
                   'outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                   'output': {'expression': {'condition_text': 'Every pair of atoms within the entity must be '
                                                               'transitively connected to one another through '
                                                               'covalent bonds.',
                                             'kind': 'COMPLEX_CONDITION',
                                             'mention_ids': ['C1.M2'],
                                             'mentioned_entities': [],
                                             'mentioned_properties': ['http://www.w3.org/1999/02/22-rdf-syntax-ns#value'],
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://w3id.org/chemrof/FullyCovalentlyBonded',
                                        'mention_id': 'C1.M1',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'CLASS'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': {'detail': 'The requirement that every pair of atoms be transitively '
                                                   'connected via covalent bonds cannot be expressed with the '
                                                   'authorized terms alone.',
                                         'reason_code': 'unsupported_semantics'},
                              'status': 'DIRECT_SYNTHESIS_REQUIRED'},
                   'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': ['FullyCovalentlyBonded'],
                                                     'mentions': [{'mention_id': 'C1.M1', 'text': 'atoms'}],
                                                     'qname': '<https://w3id.org/chemrof/FullyCovalentlyBonded>',
                                                     'ref': 'A1',
                                                     'uri': 'https://w3id.org/chemrof/FullyCovalentlyBonded'},
                                                    {'entity_types': ['rdf_property'],
                                                     'kind': 'Unknown',
                                                     'labels': [],
                                                     'mentions': [{'mention_id': 'C1.M2', 'text': 'covalent bonds'}],
                                                     'qname': '<http://www.w3.org/1999/02/22-rdf-syntax-ns#value>',
                                                     'ref': 'A2',
                                                     'uri': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#value'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C1',
                                              'logical_operator': 'IF_THEN',
                                              'source_requirement': 'When classifying a chemical entity as fully '
                                                                    'covalently bonded, the core structural '
                                                                    'requirement is that every pair of atoms within '
                                                                    'the entity must be transitively connected to '
                                                                    'one another through covalent bonds. This '
                                                                    'specific data model is intentionally flexible '
                                                                    'and open, meaning that curators are permitted '
                                                                    'to attach additional descriptive properties or '
                                                                    'annotations to the record beyond the base '
                                                                    'requirements, and standard system '
                                                                    'classifications are naturally accommodated '
                                                                    'during validation.',
                                              'text': 'When classifying a chemical entity as fully covalently '
                                                      'bonded, the core structural requirement is that every pair of '
                                                      'atoms within the entity must be transitively connected to one '
                                                      'another through covalent bonds.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': [],
                                                          'iri': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#value',
                                                          'kind': 'Unknown',
                                                          'labels': [],
                                                          'qname': '<http://www.w3.org/1999/02/22-rdf-syntax-ns#value>',
                                                          'ref': 'A2'},
                                                         {'comments': ['All pairs of atoms in this entity are '
                                                                       'transitively connected via covalent bon...'],
                                                          'iri': 'https://w3id.org/chemrof/FullyCovalentlyBonded',
                                                          'kind': 'Class',
                                                          'labels': ['FullyCovalentlyBonded'],
                                                          'qname': '<https://w3id.org/chemrof/FullyCovalentlyBonded>',
                                                          'ref': 'A1'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS',
                                         'ref': 'A1',
                                         'uri': 'https://w3id.org/chemrof/FullyCovalentlyBonded'}},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"DIRECT_SYNTHESIS_REQUIRED","reason_code":"unsupported_semantics","detail":"The '
                                         'requirement that every pair of atoms be transitively connected via '
                                         'covalent bonds cannot be expressed with the authorized terms '
                                         'alone.","expression":{"kind":"COMPLEX_CONDITION","condition":"Every pair '
                                         'of atoms within the entity must be transitively connected to one another '
                                         'through covalent '
                                         'bonds.","mentioned_properties":["A2"],"mentioned_entities":["A1"],"values":[]}}',
                                'retry_kind': None}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c07/cases/chemrof-30/trace/events.jsonl',
                              'model_io_lines': [8],
                              'step_id': 'S000022'}},
 'chemrof-58/C7': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'GROUNDED',
                   'ground_steps': 1,
                   'logical_operator': None,
                   'outcome': 'GROUNDED',
                   'output': {'expression': {'kind': 'CARDINALITY',
                                             'max_count': 1,
                                             'mention_ids': [],
                                             'min_count': 0,
                                             'path': {'steps': [{'inverse': True,
                                                                 'mention_id': 'C7.M2',
                                                                 'property_iri': 'https://w3id.org/chemrof/inchi_string',
                                                                 'supporting_fact_ids': []}]},
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://w3id.org/chemrof/inchi_string',
                                        'mention_id': 'C7.M2',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'SUBJECTS_OF'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': None,
                              'status': 'GROUNDED'},
                   'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                     'kind': 'Property',
                                                     'labels': ['inchi_string'],
                                                     'mentions': [{'mention_id': 'C7.M2',
                                                                   'text': 'standard InChI string'}],
                                                     'qname': '<https://w3id.org/chemrof/inchi_string>',
                                                     'ref': 'A1',
                                                     'uri': 'https://w3id.org/chemrof/inchi_string'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C7',
                                              'logical_operator': None,
                                              'source_requirement': 'When defining a racemic mixture—a chemical '
                                                                    'compound containing equal amounts of left- and '
                                                                    'right-handed enantiomers of a chiral molecule, '
                                                                    'such as Thalidomide—the data model is strictly '
                                                                    'closed, meaning no outside properties are '
                                                                    'permitted other than standard system types. '
                                                                    'Each record must specify exactly one string '
                                                                    'identifier. Beyond this required identifier, '
                                                                    'the record may optionally include up to one '
                                                                    'string name for the chemical entity, a single '
                                                                    'type designation, and up to one string IUPAC '
                                                                    'name, which must strictly begin with the prefix '
                                                                    '"rac-". The molecular structure can be detailed '
                                                                    'using any number of SMILES strings to encode '
                                                                    'the molecular graph without chiral or isotopic '
                                                                    'information, up to one empirical formula '
                                                                    'denoting the relative proportion of atoms, and '
                                                                    'up to one standard InChI string. For more '
                                                                    'granular InChI data, the record allows up to '
                                                                    'one main chemical formula sublayer, which must '
                                                                    'consist entirely of uppercase letters, numbers, '
                                                                    'and periods, as well as up to one atom '
                                                                    'connections sublayer detailing non-hydrogen '
                                                                    'bonds, which must start with a lowercase "c". '
                                                                    'Finally, the mixture may include up to one '
                                                                    'boolean flag indicating if it is a radical, up '
                                                                    'to one chemical role, and up to one '
                                                                    'hierarchical categorization to group or '
                                                                    'classify the entity, with both the chemical '
                                                                    'role and the subclass categorization formatted '
                                                                    'as internal nested records.',
                                              'text': 'The record may include up to one standard InChI string.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': [],
                                                          'iri': 'https://w3id.org/chemrof/inchi_string',
                                                          'kind': 'Property',
                                                          'labels': ['inchi_string'],
                                                          'qname': '<https://w3id.org/chemrof/inchi_string>',
                                                          'ref': 'A1'},
                                                         {'comments': ['A characteristic of a chemical entity that '
                                                                       'is realized under particular condi...'],
                                                          'iri': 'https://w3id.org/chemrof/ChemicalRole',
                                                          'kind': 'Class',
                                                          'labels': ['ChemicalRole'],
                                                          'qname': '<https://w3id.org/chemrof/ChemicalRole>',
                                                          'ref': 'X1'},
                                                         {'comments': ['a chemical compound that has equal amounts '
                                                                       'of left- and right-handed enantiom...'],
                                                          'iri': 'https://w3id.org/chemrof/RacemicMixture',
                                                          'kind': 'Class',
                                                          'labels': ['RacemicMixture'],
                                                          'qname': '<https://w3id.org/chemrof/RacemicMixture>',
                                                          'ref': 'X2'},
                                                         {'comments': ['A chemical formula where numbers denote '
                                                                       'relative proportion of atoms'],
                                                          'iri': 'https://w3id.org/chemrof/empirical_formula',
                                                          'kind': 'Property',
                                                          'labels': ['empirical_formula'],
                                                          'qname': '<https://w3id.org/chemrof/empirical_formula>',
                                                          'ref': 'X3'},
                                                         {'comments': [],
                                                          'iri': 'https://w3id.org/chemrof/has_chemical_role',
                                                          'kind': 'Property',
                                                          'labels': ['has_chemical_role'],
                                                          'qname': '<https://w3id.org/chemrof/has_chemical_role>',
                                                          'ref': 'X4'},
                                                         {'comments': [],
                                                          'iri': 'https://w3id.org/chemrof/id',
                                                          'kind': 'Property',
                                                          'labels': ['id'],
                                                          'qname': '<https://w3id.org/chemrof/id>',
                                                          'ref': 'X5'},
                                                         {'comments': ['The atoms in the chemical formula (except '
                                                                       'for hydrogens) are numbered in sequ...'],
                                                          'iri': 'https://w3id.org/chemrof/inchi_atom_connections_sublayer',
                                                          'kind': 'Property',
                                                          'labels': ['inchi_atom_connections_sublayer'],
                                                          'qname': '<https://w3id.org/chemrof/inchi_atom_connections_sublayer>',
                                                          'ref': 'X6'},
                                                         {'comments': ['The part of an InChI string that represents '
                                                                       'the chemical formula, occurring a...'],
                                                          'iri': 'https://w3id.org/chemrof/inchi_chemical_sublayer',
                                                          'kind': 'Property',
                                                          'labels': ['inchi_chemical_sublayer'],
                                                          'qname': '<https://w3id.org/chemrof/inchi_chemical_sublayer>',
                                                          'ref': 'X7'},
                                                         {'comments': [],
                                                          'iri': 'https://w3id.org/chemrof/is_radical',
                                                          'kind': 'Property',
                                                          'labels': ['is_radical'],
                                                          'qname': '<https://w3id.org/chemrof/is_radical>',
                                                          'ref': 'X8'},
                                                         {'comments': ['Holds between C and P if C owl:subClassOf P'],
                                                          'iri': 'https://w3id.org/chemrof/owl_subclass_of',
                                                          'kind': 'Property',
                                                          'labels': ['owl_subclass_of'],
                                                          'qname': '<https://w3id.org/chemrof/owl_subclass_of>',
                                                          'ref': 'X9'},
                                                         {'comments': ['A string encoding of a molecular graph, no '
                                                                       'chiral or isotopic information'],
                                                          'iri': 'https://w3id.org/chemrof/smiles_string',
                                                          'kind': 'Property',
                                                          'labels': ['smiles_string'],
                                                          'qname': '<https://w3id.org/chemrof/smiles_string>',
                                                          'ref': 'X10'},
                                                         {'comments': [],
                                                          'iri': 'https://w3id.org/chemrof/type',
                                                          'kind': 'Property',
                                                          'labels': ['type'],
                                                          'qname': '<https://w3id.org/chemrof/type>',
                                                          'ref': 'X11'}],
                                            'facts': []},
                               'focus': {'kind': 'SUBJECTS_OF',
                                         'ref': 'A1',
                                         'uri': 'https://w3id.org/chemrof/inchi_string'},
                               'unresolved_mentions': [{'expected_kind': 'CLASS',
                                                        'mention_id': 'C7.M1',
                                                        'text': 'record'}]},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"GROUNDED","expression":{"kind":"CARDINALITY","path":[],"min_count":0,"max_count":1}}',
                                'retry_kind': None},
                               {'feedback': 'Your previous reply could not be used: expression: a path is a '
                                            'non-empty list of steps\n'
                                            'Reply again with ONLY the JSON object described above, without markdown '
                                            'fences or commentary.',
                                'reply': '{"status":"GROUNDED","expression":{"kind":"CARDINALITY","path":[{"property":"A1","inverse":true,"fact_ids":[]}],"min_count":0,"max_count":1}}',
                                'retry_kind': 'repair'}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c11/cases/chemrof-58/trace/events.jsonl',
                              'model_io_lines': [66, 67],
                              'step_id': 'S000056'}},
 'chemrof-73/C11': {'error': None,
                    'final_context_attempt': False,
                    'first_outcome': 'SEMANTIC_GAP',
                    'ground_steps': 2,
                    'logical_operator': None,
                    'outcome': 'GROUNDED',
                    'output': {'expression': {'kind': 'CARDINALITY',
                                              'max_count': 1,
                                              'mention_ids': [],
                                              'min_count': 0,
                                              'path': {'steps': [{'inverse': True,
                                                                  'mention_id': 'C11.M1',
                                                                  'property_iri': 'https://w3id.org/chemrof/inchi_chemical_sublayer',
                                                                  'supporting_fact_ids': []},
                                                                 {'inverse': False,
                                                                  'mention_id': 'C11.M1',
                                                                  'property_iri': 'https://w3id.org/chemrof/inchi_chemical_sublayer',
                                                                  'supporting_fact_ids': []}]},
                                              'supporting_fact_ids': []},
                               'focus': {'entity_iri': 'https://w3id.org/chemrof/inchi_chemical_sublayer',
                                         'mention_id': 'C11.M1',
                                         'origin': 'EXPLICIT_MENTION',
                                         'supporting_fact_ids': [],
                                         'target_kind': 'SUBJECTS_OF'},
                               'gaps': None,
                               'immaterial_mentions': None,
                               'reason': None,
                               'status': 'GROUNDED'},
                    'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                      'kind': 'Property',
                                                      'labels': ['inchi_chemical_sublayer'],
                                                      'mentions': [{'mention_id': 'C11.M1',
                                                                    'text': 'InChI chemical sublayer'}],
                                                      'qname': '<https://w3id.org/chemrof/inchi_chemical_sublayer>',
                                                      'ref': 'A1',
                                                      'uri': 'https://w3id.org/chemrof/inchi_chemical_sublayer'}],
                                'configured_properties': [],
                                'constraint': {'constraint_id': 'C11',
                                               'logical_operator': None,
                                               'source_requirement': 'When defining a chemical entity, which '
                                                                     'represents a discrete structure of one or more '
                                                                     'atoms describable by a chemical formula, the '
                                                                     'data model is open, allowing additional '
                                                                     'properties beyond the specified rules while '
                                                                     'explicitly ignoring system type declarations. '
                                                                     'Each entity must specify exactly one '
                                                                     'string-based identifier. It may also include '
                                                                     'at most one string-based name, such as nickel '
                                                                     'or carbon-16, and at most one string-based '
                                                                     'IUPAC name. To describe its structure, you may '
                                                                     'provide at most one empirical formula denoting '
                                                                     'the relative proportion of atoms, like CH2O '
                                                                     'for glucose. The entity can also include at '
                                                                     'most one InChI string and at most one InChI '
                                                                     'chemical sublayer; this sublayer acts as the '
                                                                     'main chemical formula and must be a string '
                                                                     'consisting exclusively of uppercase letters, '
                                                                     'numbers, and periods. Additionally, the entity '
                                                                     'may feature one or more SMILES strings, which '
                                                                     'encode the molecular graph without chiral or '
                                                                     'isotopic information, acknowledging that '
                                                                     'multiple valid SMILES can represent the same '
                                                                     'structure, just as CCO, OCC, and C(O)C all '
                                                                     'specify ethanol. A single boolean value can be '
                                                                     'provided to indicate whether the entity is a '
                                                                     'radical. The entity can have at most one type '
                                                                     'designation and at most one chemical role, '
                                                                     'with the role structured as an internal nested '
                                                                     'record. Finally, the entity may be '
                                                                     'hierarchically categorized under at most one '
                                                                     'parent class, also formatted as an internal '
                                                                     'nested record. In this model, these parent '
                                                                     'classes often act as metaclasses representing '
                                                                     'groupings or specific countable elements, '
                                                                     'allowing the entity to be connected either as '
                                                                     'a subtype of a broader grouping, like an '
                                                                     'alkane being a hydrocarbon, or classified '
                                                                     'directly into a grouping, such as methane '
                                                                     'being a hydrocarbon.',
                                               'text': 'Each entity may include at most one InChI chemical '
                                                       'sublayer.'},
                                'domain_context': None,
                                'evidence': {'entities': [{'comments': ['The part of an InChI string that represents '
                                                                        'the chemical formula, occurring a...'],
                                                           'iri': 'https://w3id.org/chemrof/inchi_chemical_sublayer',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_chemical_sublayer'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_chemical_sublayer>',
                                                           'ref': 'A1'},
                                                          {'comments': ['A discrete structure that is one or more '
                                                                        'atoms that can be described by a che...'],
                                                           'iri': 'https://w3id.org/chemrof/ChemicalEntity',
                                                           'kind': 'Class',
                                                           'labels': ['ChemicalEntity'],
                                                           'qname': '<https://w3id.org/chemrof/ChemicalEntity>',
                                                           'ref': 'X1'},
                                                          {'comments': ['A characteristic of a chemical entity that '
                                                                        'is realized under particular condi...'],
                                                           'iri': 'https://w3id.org/chemrof/ChemicalRole',
                                                           'kind': 'Class',
                                                           'labels': ['ChemicalRole'],
                                                           'qname': '<https://w3id.org/chemrof/ChemicalRole>',
                                                           'ref': 'X2'},
                                                          {'comments': ['A chemical formula where numbers denote '
                                                                        'relative proportion of atoms'],
                                                           'iri': 'https://w3id.org/chemrof/empirical_formula',
                                                           'kind': 'Property',
                                                           'labels': ['empirical_formula'],
                                                           'qname': '<https://w3id.org/chemrof/empirical_formula>',
                                                           'ref': 'X3'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/has_chemical_role',
                                                           'kind': 'Property',
                                                           'labels': ['has_chemical_role'],
                                                           'qname': '<https://w3id.org/chemrof/has_chemical_role>',
                                                           'ref': 'X4'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/id',
                                                           'kind': 'Property',
                                                           'labels': ['id'],
                                                           'qname': '<https://w3id.org/chemrof/id>',
                                                           'ref': 'X5'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/inchi_string',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_string'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_string>',
                                                           'ref': 'X6'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/is_radical',
                                                           'kind': 'Property',
                                                           'labels': ['is_radical'],
                                                           'qname': '<https://w3id.org/chemrof/is_radical>',
                                                           'ref': 'X7'},
                                                          {'comments': ['Holds between C and P if C owl:subClassOf '
                                                                        'P'],
                                                           'iri': 'https://w3id.org/chemrof/owl_subclass_of',
                                                           'kind': 'Property',
                                                           'labels': ['owl_subclass_of'],
                                                           'qname': '<https://w3id.org/chemrof/owl_subclass_of>',
                                                           'ref': 'X8'},
                                                          {'comments': ['A string encoding of a molecular graph, no '
                                                                        'chiral or isotopic information'],
                                                           'iri': 'https://w3id.org/chemrof/smiles_string',
                                                           'kind': 'Property',
                                                           'labels': ['smiles_string'],
                                                           'qname': '<https://w3id.org/chemrof/smiles_string>',
                                                           'ref': 'X9'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/type',
                                                           'kind': 'Property',
                                                           'labels': ['type'],
                                                           'qname': '<https://w3id.org/chemrof/type>',
                                                           'ref': 'X10'}],
                                             'facts': []},
                                'focus': {'kind': 'SUBJECTS_OF',
                                          'ref': 'A1',
                                          'uri': 'https://w3id.org/chemrof/inchi_chemical_sublayer'}},
                    'replies': [{'feedback': None,
                                 'reply': '{"status":"GROUNDED","expression":{"kind":"CARDINALITY","path":[],"min_count":0,"max_count":1}}',
                                 'retry_kind': None},
                                {'feedback': 'Your previous reply could not be used: expression: a path is a '
                                             'non-empty list of steps\n'
                                             'Reply again with ONLY the JSON object described above, without '
                                             'markdown fences or commentary.',
                                 'reply': '{"status":"GROUNDED","expression":{"kind":"CARDINALITY","path":[{"property":"A1","inverse":true,"fact_ids":[]},{"property":"A1","inverse":false,"fact_ids":[]}],"min_count":0,"max_count":1}}',
                                 'retry_kind': 'repair'}],
                    'source': {'file': 'experiments/point12/expanded/runs/nl2-c04/cases/chemrof-73/trace/events.jsonl',
                               'model_io_lines': [102, 103],
                               'step_id': 'S000128'}},
 'chemrof-73/C12': {'error': None,
                    'final_context_attempt': False,
                    'first_outcome': 'SEMANTIC_GAP',
                    'ground_steps': 3,
                    'logical_operator': None,
                    'outcome': 'GROUNDED',
                    'output': {'expression': {'kind': 'CARDINALITY',
                                              'mention_ids': [],
                                              'min_count': 0,
                                              'path': {'steps': [{'inverse': False,
                                                                  'mention_id': 'C12.M2',
                                                                  'property_iri': 'https://w3id.org/chemrof/smiles_string',
                                                                  'supporting_fact_ids': []}]},
                                              'supporting_fact_ids': []},
                               'focus': {'entity_iri': 'https://w3id.org/chemrof/ChemicalEntity',
                                         'mention_id': 'C12.M1',
                                         'origin': 'EXPLICIT_MENTION',
                                         'supporting_fact_ids': [],
                                         'target_kind': 'CLASS'},
                               'gaps': None,
                               'immaterial_mentions': None,
                               'reason': None,
                               'status': 'GROUNDED'},
                    'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                      'kind': 'Class',
                                                      'labels': ['ChemicalEntity'],
                                                      'mentions': [{'mention_id': 'C12.M1', 'text': 'entity'}],
                                                      'qname': '<https://w3id.org/chemrof/ChemicalEntity>',
                                                      'ref': 'A1',
                                                      'uri': 'https://w3id.org/chemrof/ChemicalEntity'},
                                                     {'entity_types': ['rdf_property'],
                                                      'kind': 'Property',
                                                      'labels': ['smiles_string'],
                                                      'mentions': [{'mention_id': 'C12.M2',
                                                                    'text': 'SMILES strings'}],
                                                      'qname': '<https://w3id.org/chemrof/smiles_string>',
                                                      'ref': 'A2',
                                                      'uri': 'https://w3id.org/chemrof/smiles_string'}],
                                'configured_properties': [],
                                'constraint': {'constraint_id': 'C12',
                                               'logical_operator': None,
                                               'source_requirement': 'When defining a chemical entity, which '
                                                                     'represents a discrete structure of one or more '
                                                                     'atoms describable by a chemical formula, the '
                                                                     'data model is open, allowing additional '
                                                                     'properties beyond the specified rules while '
                                                                     'explicitly ignoring system type declarations. '
                                                                     'Each entity must specify exactly one '
                                                                     'string-based identifier. It may also include '
                                                                     'at most one string-based name, such as nickel '
                                                                     'or carbon-16, and at most one string-based '
                                                                     'IUPAC name. To describe its structure, you may '
                                                                     'provide at most one empirical formula denoting '
                                                                     'the relative proportion of atoms, like CH2O '
                                                                     'for glucose. The entity can also include at '
                                                                     'most one InChI string and at most one InChI '
                                                                     'chemical sublayer; this sublayer acts as the '
                                                                     'main chemical formula and must be a string '
                                                                     'consisting exclusively of uppercase letters, '
                                                                     'numbers, and periods. Additionally, the entity '
                                                                     'may feature one or more SMILES strings, which '
                                                                     'encode the molecular graph without chiral or '
                                                                     'isotopic information, acknowledging that '
                                                                     'multiple valid SMILES can represent the same '
                                                                     'structure, just as CCO, OCC, and C(O)C all '
                                                                     'specify ethanol. A single boolean value can be '
                                                                     'provided to indicate whether the entity is a '
                                                                     'radical. The entity can have at most one type '
                                                                     'designation and at most one chemical role, '
                                                                     'with the role structured as an internal nested '
                                                                     'record. Finally, the entity may be '
                                                                     'hierarchically categorized under at most one '
                                                                     'parent class, also formatted as an internal '
                                                                     'nested record. In this model, these parent '
                                                                     'classes often act as metaclasses representing '
                                                                     'groupings or specific countable elements, '
                                                                     'allowing the entity to be connected either as '
                                                                     'a subtype of a broader grouping, like an '
                                                                     'alkane being a hydrocarbon, or classified '
                                                                     'directly into a grouping, such as methane '
                                                                     'being a hydrocarbon.',
                                               'text': 'Each entity may feature one or more SMILES strings.'},
                                'domain_context': None,
                                'evidence': {'entities': [{'comments': ['A discrete structure that is one or more '
                                                                        'atoms that can be described by a che...'],
                                                           'iri': 'https://w3id.org/chemrof/ChemicalEntity',
                                                           'kind': 'Class',
                                                           'labels': ['ChemicalEntity'],
                                                           'qname': '<https://w3id.org/chemrof/ChemicalEntity>',
                                                           'ref': 'A1'},
                                                          {'comments': ['A string encoding of a molecular graph, no '
                                                                        'chiral or isotopic information'],
                                                           'iri': 'https://w3id.org/chemrof/smiles_string',
                                                           'kind': 'Property',
                                                           'labels': ['smiles_string'],
                                                           'qname': '<https://w3id.org/chemrof/smiles_string>',
                                                           'ref': 'A2'},
                                                          {'comments': ['A characteristic of a chemical entity that '
                                                                        'is realized under particular condi...'],
                                                           'iri': 'https://w3id.org/chemrof/ChemicalRole',
                                                           'kind': 'Class',
                                                           'labels': ['ChemicalRole'],
                                                           'qname': '<https://w3id.org/chemrof/ChemicalRole>',
                                                           'ref': 'X1'},
                                                          {'comments': ['A chemical formula where numbers denote '
                                                                        'relative proportion of atoms'],
                                                           'iri': 'https://w3id.org/chemrof/empirical_formula',
                                                           'kind': 'Property',
                                                           'labels': ['empirical_formula'],
                                                           'qname': '<https://w3id.org/chemrof/empirical_formula>',
                                                           'ref': 'X2'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/has_chemical_role',
                                                           'kind': 'Property',
                                                           'labels': ['has_chemical_role'],
                                                           'qname': '<https://w3id.org/chemrof/has_chemical_role>',
                                                           'ref': 'X3'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/id',
                                                           'kind': 'Property',
                                                           'labels': ['id'],
                                                           'qname': '<https://w3id.org/chemrof/id>',
                                                           'ref': 'X4'},
                                                          {'comments': ['The part of an InChI string that represents '
                                                                        'the chemical formula, occurring a...'],
                                                           'iri': 'https://w3id.org/chemrof/inchi_chemical_sublayer',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_chemical_sublayer'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_chemical_sublayer>',
                                                           'ref': 'X5'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/inchi_string',
                                                           'kind': 'Property',
                                                           'labels': ['inchi_string'],
                                                           'qname': '<https://w3id.org/chemrof/inchi_string>',
                                                           'ref': 'X6'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/is_radical',
                                                           'kind': 'Property',
                                                           'labels': ['is_radical'],
                                                           'qname': '<https://w3id.org/chemrof/is_radical>',
                                                           'ref': 'X7'},
                                                          {'comments': ['Holds between C and P if C owl:subClassOf '
                                                                        'P'],
                                                           'iri': 'https://w3id.org/chemrof/owl_subclass_of',
                                                           'kind': 'Property',
                                                           'labels': ['owl_subclass_of'],
                                                           'qname': '<https://w3id.org/chemrof/owl_subclass_of>',
                                                           'ref': 'X8'},
                                                          {'comments': [],
                                                           'iri': 'https://w3id.org/chemrof/type',
                                                           'kind': 'Property',
                                                           'labels': ['type'],
                                                           'qname': '<https://w3id.org/chemrof/type>',
                                                           'ref': 'X9'}],
                                             'facts': []},
                                'focus': {'kind': 'CLASS',
                                          'ref': 'A1',
                                          'uri': 'https://w3id.org/chemrof/ChemicalEntity'}},
                    'replies': [{'feedback': None,
                                 'reply': '{"status":"GROUNDED","expression":{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":0,"max_count":null}}',
                                 'retry_kind': None}],
                    'source': {'file': 'experiments/point12/expanded/runs/nl2-c04/cases/chemrof-73/trace/events.jsonl',
                               'model_io_lines': [113],
                               'step_id': 'S000152'}},
 'dbpedia-4/C1': {'error': None,
                  'final_context_attempt': False,
                  'first_outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                  'ground_steps': 1,
                  'logical_operator': None,
                  'outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                  'output': {'expression': {'condition_text': "A person's height must be a positive decimal number",
                                            'kind': 'COMPLEX_CONDITION',
                                            'mention_ids': ['C1.M2'],
                                            'mentioned_entities': [],
                                            'mentioned_properties': ['http://dbpedia.org/ontology/height'],
                                            'supporting_fact_ids': []},
                             'focus': {'entity_iri': 'http://dbpedia.org/ontology/Person',
                                       'mention_id': 'C1.M1',
                                       'origin': 'EXPLICIT_MENTION',
                                       'supporting_fact_ids': [],
                                       'target_kind': 'CLASS'},
                             'gaps': None,
                             'immaterial_mentions': None,
                             'reason': {'detail': 'The constraint requires a positive decimal value, which cannot be '
                                                  'expressed with the available literals.',
                                        'reason_code': 'unsupported_semantics'},
                             'status': 'DIRECT_SYNTHESIS_REQUIRED'},
                  'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                    'kind': 'Class',
                                                    'labels': ['person'],
                                                    'mentions': [{'mention_id': 'C1.M1', 'text': "person's"}],
                                                    'qname': '<http://dbpedia.org/ontology/Person>',
                                                    'ref': 'A1',
                                                    'uri': 'http://dbpedia.org/ontology/Person'},
                                                   {'entity_types': ['rdf_property'],
                                                    'kind': 'Property',
                                                    'labels': [],
                                                    'mentions': [{'mention_id': 'C1.M2', 'text': 'height'}],
                                                    'qname': '<http://dbpedia.org/ontology/height>',
                                                    'ref': 'A2',
                                                    'uri': 'http://dbpedia.org/ontology/height'}],
                              'configured_properties': [],
                              'constraint': {'constraint_id': 'C1',
                                             'logical_operator': None,
                                             'source_requirement': "A person's height must be a positive decimal "
                                                                   'number.',
                                             'text': "A person's height must be a positive decimal number."},
                              'domain_context': None,
                              'evidence': {'entities': [{'comments': [],
                                                         'iri': 'http://dbpedia.org/ontology/Person',
                                                         'kind': 'Class',
                                                         'labels': ['person'],
                                                         'qname': '<http://dbpedia.org/ontology/Person>',
                                                         'ref': 'A1'},
                                                        {'comments': [],
                                                         'iri': 'http://dbpedia.org/ontology/height',
                                                         'kind': 'Property',
                                                         'labels': [],
                                                         'qname': '<http://dbpedia.org/ontology/height>',
                                                         'ref': 'A2'}],
                                           'facts': []},
                              'focus': {'kind': 'CLASS', 'ref': 'A1', 'uri': 'http://dbpedia.org/ontology/Person'}},
                  'replies': [{'feedback': None,
                               'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":null},{"kind":"VALUE_TYPE","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"datatype":"DECIMAL"},{"kind":"COMPARISON","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"operator":">","literal":{"text":"0","datatype":"DECIMAL"}}]}}',
                               'retry_kind': None},
                              {'feedback': "Your previous reply could not be used: expression.AND[3]: '0' is not "
                                           'written in the constraint\n'
                                           'Reply again with ONLY the JSON object described above, without markdown '
                                           'fences or commentary.',
                               'reply': '{"status":"DIRECT_SYNTHESIS_REQUIRED","reason_code":"unsupported_semantics","detail":"The '
                                        'constraint requires a positive decimal value, which cannot be expressed '
                                        'with the available '
                                        'literals.","expression":{"kind":"COMPLEX_CONDITION","condition":"A '
                                        "person's height must be a positive decimal "
                                        'number","mentioned_properties":["A2"],"mentioned_entities":["A1"],"values":[]}}',
                               'retry_kind': 'repair'}],
                  'source': {'file': 'experiments/point12/expanded/runs/nl2-c01/cases/dbpedia-4/trace/events.jsonl',
                             'model_io_lines': [6, 7],
                             'step_id': 'S000005'}},
 'dbpedia-6/C1': {'error': None,
                  'final_context_attempt': False,
                  'first_outcome': 'SEMANTIC_GAP',
                  'ground_steps': 2,
                  'logical_operator': None,
                  'outcome': 'GROUNDED',
                  'output': {'expression': {'kind': 'LOGICAL',
                                            'mention_ids': [],
                                            'operands': [{'kind': 'CARDINALITY',
                                                          'mention_ids': [],
                                                          'min_count': 1,
                                                          'path': {'steps': [{'inverse': False,
                                                                              'mention_id': 'C1.M2',
                                                                              'property_iri': 'http://dbpedia.org/ontology/rating',
                                                                              'supporting_fact_ids': []}]},
                                                          'supporting_fact_ids': []},
                                                         {'datatype': 'INTEGER',
                                                          'kind': 'VALUE_TYPE',
                                                          'mention_ids': [],
                                                          'path': {'steps': [{'inverse': False,
                                                                              'mention_id': 'C1.M2',
                                                                              'property_iri': 'http://dbpedia.org/ontology/rating',
                                                                              'supporting_fact_ids': []}]},
                                                          'supporting_fact_ids': [],
                                                          'value_kind': 'DATATYPE'},
                                                         {'kind': 'COMPARISON',
                                                          'mention_ids': [],
                                                          'operator': '>=',
                                                          'path': {'steps': [{'inverse': False,
                                                                              'mention_id': 'C1.M2',
                                                                              'property_iri': 'http://dbpedia.org/ontology/rating',
                                                                              'supporting_fact_ids': []}]},
                                                          'right_literal': {'datatype': 'INTEGER',
                                                                            'lexical_form': '1'},
                                                          'supporting_fact_ids': []},
                                                         {'kind': 'COMPARISON',
                                                          'mention_ids': [],
                                                          'operator': '<=',
                                                          'path': {'steps': [{'inverse': False,
                                                                              'mention_id': 'C1.M2',
                                                                              'property_iri': 'http://dbpedia.org/ontology/rating',
                                                                              'supporting_fact_ids': []}]},
                                                          'right_literal': {'datatype': 'INTEGER',
                                                                            'lexical_form': '5'},
                                                          'supporting_fact_ids': []}],
                                            'operator': 'AND',
                                            'supporting_fact_ids': []},
                             'focus': {'entity_iri': 'http://dbpedia.org/ontology/Film',
                                       'mention_id': 'C1.M1',
                                       'origin': 'EXPLICIT_MENTION',
                                       'supporting_fact_ids': [],
                                       'target_kind': 'CLASS'},
                             'gaps': None,
                             'immaterial_mentions': None,
                             'reason': None,
                             'status': 'GROUNDED'},
                  'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                    'kind': 'Class',
                                                    'labels': ['movie'],
                                                    'mentions': [{'mention_id': 'C1.M1', 'text': 'film'},
                                                                 {'mention_id': 'C1.M3', 'text': 'integer'}],
                                                    'qname': '<http://dbpedia.org/ontology/Film>',
                                                    'ref': 'A1',
                                                    'uri': 'http://dbpedia.org/ontology/Film'},
                                                   {'entity_types': ['rdf_property'],
                                                    'kind': 'Property',
                                                    'labels': [],
                                                    'mentions': [{'mention_id': 'C1.M2', 'text': 'rating'}],
                                                    'qname': '<http://dbpedia.org/ontology/rating>',
                                                    'ref': 'A2',
                                                    'uri': 'http://dbpedia.org/ontology/rating'}],
                              'configured_properties': [],
                              'constraint': {'constraint_id': 'C1',
                                             'logical_operator': None,
                                             'source_requirement': "A film's rating must be an integer between 1 and "
                                                                   '5.',
                                             'text': "A film's rating must be an integer between 1 and 5."},
                              'domain_context': None,
                              'evidence': {'entities': [{'comments': [],
                                                         'iri': 'http://dbpedia.org/ontology/Film',
                                                         'kind': 'Class',
                                                         'labels': ['movie'],
                                                         'qname': '<http://dbpedia.org/ontology/Film>',
                                                         'ref': 'A1'},
                                                        {'comments': [],
                                                         'iri': 'http://dbpedia.org/ontology/rating',
                                                         'kind': 'Property',
                                                         'labels': [],
                                                         'qname': '<http://dbpedia.org/ontology/rating>',
                                                         'ref': 'A2'}],
                                           'facts': []},
                              'focus': {'kind': 'CLASS', 'ref': 'A1', 'uri': 'http://dbpedia.org/ontology/Film'}},
                  'replies': [{'feedback': None,
                               'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":null},{"kind":"VALUE_TYPE","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"datatype":"INTEGER"},{"kind":"COMPARISON","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"operator":">=","literal":{"text":"1","datatype":"INTEGER"}},{"kind":"COMPARISON","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"operator":"<=","literal":{"text":"5","datatype":"INTEGER"}}]}}',
                               'retry_kind': None}],
                  'source': {'file': 'experiments/point12/expanded/runs/nl2-c01/cases/dbpedia-6/trace/events.jsonl',
                             'model_io_lines': [10],
                             'step_id': 'S000012'}},
 'dbpedia-9/C1': {'error': None,
                  'final_context_attempt': False,
                  'first_outcome': 'SEMANTIC_GAP',
                  'ground_steps': 3,
                  'logical_operator': None,
                  'outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                  'output': {'expression': {'condition_text': 'For each instance of Country, the countryCode '
                                                              'property value must be exactly two uppercase letters.',
                                            'kind': 'COMPLEX_CONDITION',
                                            'mention_ids': ['C1.M1'],
                                            'mentioned_entities': [],
                                            'mentioned_properties': ['http://dbpedia.org/ontology/countryCode'],
                                            'supporting_fact_ids': []},
                             'focus': {'entity_iri': 'http://dbpedia.org/ontology/Country',
                                       'mention_id': 'C1.M2',
                                       'origin': 'EXPLICIT_MENTION',
                                       'supporting_fact_ids': [],
                                       'target_kind': 'CLASS'},
                             'gaps': None,
                             'immaterial_mentions': None,
                             'reason': {'detail': 'The constraint requires a condition on the countryCode property, '
                                                  'but no configured property is available, so it cannot be '
                                                  'expressed with the supported expression kinds.',
                                        'reason_code': 'unsupported_semantics'},
                             'status': 'DIRECT_SYNTHESIS_REQUIRED'},
                  'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                    'kind': 'Property',
                                                    'labels': [],
                                                    'mentions': [{'mention_id': 'C1.M1', 'text': 'country code'}],
                                                    'qname': '<http://dbpedia.org/ontology/countryCode>',
                                                    'ref': 'A1',
                                                    'uri': 'http://dbpedia.org/ontology/countryCode'},
                                                   {'entity_types': ['class'],
                                                    'kind': 'Class',
                                                    'labels': ['country'],
                                                    'mentions': [{'mention_id': 'C1.M2',
                                                                  'text': 'uppercase letters'}],
                                                    'qname': '<http://dbpedia.org/ontology/Country>',
                                                    'ref': 'A2',
                                                    'uri': 'http://dbpedia.org/ontology/Country'}],
                              'configured_properties': [],
                              'constraint': {'constraint_id': 'C1',
                                             'logical_operator': None,
                                             'source_requirement': 'A country code must be exactly two uppercase '
                                                                   'letters.',
                                             'text': 'A country code must be exactly two uppercase letters.'},
                              'domain_context': None,
                              'evidence': {'entities': [{'comments': [],
                                                         'iri': 'http://dbpedia.org/ontology/Country',
                                                         'kind': 'Class',
                                                         'labels': ['country'],
                                                         'qname': '<http://dbpedia.org/ontology/Country>',
                                                         'ref': 'A2'},
                                                        {'comments': [],
                                                         'iri': 'http://dbpedia.org/ontology/countryCode',
                                                         'kind': 'Property',
                                                         'labels': [],
                                                         'qname': '<http://dbpedia.org/ontology/countryCode>',
                                                         'ref': 'A1'}],
                                           'facts': []},
                              'focus': {'kind': 'CLASS', 'ref': 'A2', 'uri': 'http://dbpedia.org/ontology/Country'}},
                  'replies': [{'feedback': None,
                               'reply': '{\n'
                                        '  "status": "DIRECT_SYNTHESIS_REQUIRED",\n'
                                        '  "reason_code": "unsupported_semantics",\n'
                                        '  "detail": "The constraint requires a condition on the countryCode '
                                        'property, but no configured property is available, so it cannot be '
                                        'expressed with the supported expression kinds.",\n'
                                        '  "expression": {\n'
                                        '    "kind": "COMPLEX_CONDITION",\n'
                                        '    "condition": "For each instance of Country, the countryCode property '
                                        'value must be exactly two uppercase letters.",\n'
                                        '    "mentioned_properties": ["A1"],\n'
                                        '    "mentioned_entities": [],\n'
                                        '    "values": []\n'
                                        '  }\n'
                                        '}',
                               'retry_kind': None}],
                  'source': {'file': 'experiments/point12/expanded/runs/nl2-c08/cases/dbpedia-9/trace/events.jsonl',
                             'model_io_lines': [11],
                             'step_id': 'S000020'}},
 'dcat-14/C2': {'error': None,
                'final_context_attempt': False,
                'first_outcome': 'GROUNDED',
                'ground_steps': 1,
                'logical_operator': 'IF_THEN',
                'outcome': 'GROUNDED',
                'output': {'expression': {'condition': {'kind': 'CARDINALITY',
                                                        'mention_ids': [],
                                                        'min_count': 1,
                                                        'path': {'steps': [{'inverse': False,
                                                                            'mention_id': 'C2.M1',
                                                                            'property_iri': 'http://www.w3.org/2004/02/skos/core#notation',
                                                                            'supporting_fact_ids': []}]},
                                                        'supporting_fact_ids': []},
                                          'consequence': {'datatype': 'STRING',
                                                          'kind': 'VALUE_TYPE',
                                                          'mention_ids': [],
                                                          'path': {'steps': [{'inverse': False,
                                                                              'mention_id': 'C2.M1',
                                                                              'property_iri': 'http://www.w3.org/2004/02/skos/core#notation',
                                                                              'supporting_fact_ids': []}]},
                                                          'supporting_fact_ids': [],
                                                          'value_kind': 'DATATYPE'},
                                          'kind': 'IF_THEN',
                                          'mention_ids': [],
                                          'supporting_fact_ids': []},
                           'focus': {'entity_iri': 'http://www.w3.org/ns/adms#Identifier',
                                     'mention_id': 'C2.M4',
                                     'origin': 'EXPLICIT_MENTION',
                                     'supporting_fact_ids': [],
                                     'target_kind': 'CLASS'},
                           'gaps': None,
                           'immaterial_mentions': None,
                           'reason': None,
                           'status': 'GROUNDED'},
                'payload': {'authorized_terms': [{'entity_types': ['datatype_property'],
                                                  'kind': 'DatatypeProperty',
                                                  'labels': ['notation'],
                                                  'mentions': [{'mention_id': 'C2.M1',
                                                                'text': 'classification code'}],
                                                  'qname': '<http://www.w3.org/2004/02/skos/core#notation>',
                                                  'ref': 'A1',
                                                  'uri': 'http://www.w3.org/2004/02/skos/core#notation'},
                                                 {'entity_types': ['class'],
                                                  'kind': 'Class',
                                                  'labels': ['Identifier'],
                                                  'mentions': [{'mention_id': 'C2.M4',
                                                                'text': 'specific identifier URL'}],
                                                  'qname': '<http://www.w3.org/ns/adms#Identifier>',
                                                  'ref': 'A2',
                                                  'uri': 'http://www.w3.org/ns/adms#Identifier'}],
                            'configured_properties': [],
                            'constraint': {'constraint_id': 'C2',
                                           'logical_operator': 'IF_THEN',
                                           'source_requirement': 'When configuring an Identifier record, which '
                                                                 'represents a complex identifier type based on '
                                                                 'standard data type catalogs, you may provide a '
                                                                 'maximum of one notation. This notation serves as '
                                                                 'the actual content string or classification code '
                                                                 'used to uniquely identify the concept within its '
                                                                 'specific scheme. If provided, this classification '
                                                                 'code must be recorded as a literal text value '
                                                                 'rather than a web link or specific identifier URL. '
                                                                 'Any violation of these constraints is considered a '
                                                                 'validation error and will be reported with a '
                                                                 'severity level of violation.',
                                           'text': 'If provided, this classification code must be recorded as a '
                                                   'literal text value rather than a web link or specific identifier '
                                                   'URL.'},
                            'domain_context': None,
                            'evidence': {'entities': [{'comments': ['A notation, also known as classification code, '
                                                                    'is a string of characters such as "T58.5" or '
                                                                    '"303.4833" used to uniquely identify a concept '
                                                                    'within the scope of a given concept scheme.'],
                                                       'iri': 'http://www.w3.org/2004/02/skos/core#notation',
                                                       'kind': 'DatatypeProperty',
                                                       'labels': ['notation'],
                                                       'qname': '<http://www.w3.org/2004/02/skos/core#notation>',
                                                       'ref': 'A1'},
                                                      {'comments': ['This class is based on the UN/CEFACT Identifier '
                                                                    'complex type defined in See Section 5.8 of Core '
                                                                    'Components Data Type Catalogue Version 3.1 '
                                                                    '(http://www.unece.org/fileadmin/DAM/cefact/codesfortrade/CCTS/CCTS-DTCatalogueVersion3p1.pdf) '
                                                                    'In RDF this is expressed using the following '
                                                                    'properties: - the content string should be '
                                                                    'provided using skos:notation, datatyped with '
                                                                    'the identifier scheme (inclduing the version '
                                                                    'number if appropriate); - use dcterms:creator '
                                                                    'to link to a class describing the agency that '
                                                                    'manages the identifier scheme or '
                                                                    'adms:schemaAgency to provide the name as a '
                                                                    'literal. Although not part of the ADMS '
                                                                    'conceptual model, it may be useful to provide '
                                                                    'further properties to the Identifier class such '
                                                                    'as dcterms:created to provide the date on which '
                                                                    'the identifier was issued.'],
                                                       'iri': 'http://www.w3.org/ns/adms#Identifier',
                                                       'kind': 'Class',
                                                       'labels': ['Identifier'],
                                                       'qname': '<http://www.w3.org/ns/adms#Identifier>',
                                                       'ref': 'A2'}],
                                         'facts': []},
                            'focus': {'kind': 'CLASS', 'ref': 'A2', 'uri': 'http://www.w3.org/ns/adms#Identifier'},
                            'unresolved_mentions': [{'expected_kind': 'CLASS',
                                                     'mention_id': 'C2.M2',
                                                     'text': 'literal text value'},
                                                    {'expected_kind': 'CLASS',
                                                     'mention_id': 'C2.M3',
                                                     'text': 'web link'}]},
                'replies': [{'feedback': None,
                             'reply': '{"status":"GROUNDED","expression":{"kind":"IF_THEN","condition":{"kind":"CARDINALITY","path":[{"property":"A1","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":null},"consequence":{"kind":"VALUE_TYPE","path":[{"property":"A1","inverse":false,"fact_ids":[]}],"datatype":"STRING"}}}',
                             'retry_kind': None}],
                'source': {'file': 'experiments/point12/expanded/runs/nl2-c01/cases/dcat-14/trace/events.jsonl',
                           'model_io_lines': [13],
                           'step_id': 'S000010'}},
 'dcat-15/C12': {'error': None,
                 'final_context_attempt': False,
                 'first_outcome': 'SEMANTIC_GAP',
                 'ground_steps': 4,
                 'logical_operator': None,
                 'outcome': 'SEMANTIC_GAP',
                 'output': {'expression': None,
                            'focus': None,
                            'gaps': [{'alternatives': [],
                                      'constraint_id': 'C12',
                                      'detail': 'The constraint requires a class representing an identifier URL, '
                                                'which is not among the authorized terms.',
                                      'gap_id': 'G:C12:MISSING_TERM:C12.M3',
                                      'kind': 'MISSING_TERM',
                                      'mention_id': 'C12.M3',
                                      'nominated': [],
                                      'parameter': None,
                                      'phrase': 'URL',
                                      'proposed_value': None,
                                      'role': 'class'}],
                            'immaterial_mentions': None,
                            'reason': None,
                            'status': 'SEMANTIC_GAP'},
                 'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                   'kind': 'Property',
                                                   'labels': ['Publisher'],
                                                   'mentions': [{'mention_id': 'C12.M1', 'text': 'publisher'}],
                                                   'qname': '<http://purl.org/dc/terms/publisher>',
                                                   'ref': 'A1',
                                                   'uri': 'http://purl.org/dc/terms/publisher'},
                                                  {'entity_types': ['class'],
                                                   'kind': 'Class',
                                                   'labels': ['Dataset'],
                                                   'mentions': [{'mention_id': 'C12.M2', 'text': 'identifier'}],
                                                   'qname': '<http://www.w3.org/ns/dcat#Dataset>',
                                                   'ref': 'A2',
                                                   'uri': 'http://www.w3.org/ns/dcat#Dataset'}],
                             'configured_properties': [],
                             'constraint': {'constraint_id': 'C12',
                                            'logical_operator': None,
                                            'source_requirement': 'When defining a Catalog, which serves as a '
                                                                  'curated collection of metadata about resources, '
                                                                  'several constraints apply.   The catalog must '
                                                                  'include at least one title and at least one '
                                                                  'description, both provided as text. It is also '
                                                                  'required to specify exactly one publisher '
                                                                  'responsible for making the resource available, '
                                                                  'which must be provided as a specific identifier '
                                                                  'URL. Furthermore, the catalog must list at least '
                                                                  'one dataset. If you choose to record the dates '
                                                                  'when the catalog was formally issued or last '
                                                                  'modified, you may provide at most one of each, '
                                                                  'and they must be formatted strictly as either a '
                                                                  'date or a date-time value.   The catalog can be '
                                                                  'structured hierarchically, meaning it may be '
                                                                  'included in at most one parent catalog, while any '
                                                                  'parts of a catalog must also be catalogs. It may '
                                                                  'also include catalog records that describe the '
                                                                  'registration of individual datasets or data '
                                                                  'services.   For legal and informational purposes, '
                                                                  'the catalog can link to at most one license '
                                                                  'document giving official permission for its use, '
                                                                  'at most one rights statement detailing '
                                                                  'intellectual property rights, and at most one '
                                                                  'homepage document. Finally, any specified '
                                                                  'languages, spatial coverage characteristics, or '
                                                                  'theme taxonomies used to classify the datasets '
                                                                  'must be provided as specific identifier URLs.  '
                                                                  'Any violation of the specified constraints '
                                                                  'results in a validation error with severity level '
                                                                  'Violation',
                                            'text': 'The publisher must be provided as a specific identifier URL.'},
                             'domain_context': None,
                             'evidence': {'entities': [{'comments': ['An entity responsible for making the resource '
                                                                     'available.'],
                                                        'iri': 'http://purl.org/dc/terms/publisher',
                                                        'kind': 'Property',
                                                        'labels': ['Publisher'],
                                                        'qname': '<http://purl.org/dc/terms/publisher>',
                                                        'ref': 'A1'},
                                                       {'comments': ['A collection of data, published or curated by '
                                                                     'a single source, and available for access or '
                                                                     'download in one or more representations.'],
                                                        'iri': 'http://www.w3.org/ns/dcat#Dataset',
                                                        'kind': 'Class',
                                                        'labels': ['Dataset'],
                                                        'qname': '<http://www.w3.org/ns/dcat#Dataset>',
                                                        'ref': 'A2'},
                                                       {'comments': ['A legal document giving official permission to '
                                                                     'do something with a resource.'],
                                                        'iri': 'http://purl.org/dc/terms/LicenseDocument',
                                                        'kind': 'Class',
                                                        'labels': ['License Document'],
                                                        'qname': '<http://purl.org/dc/terms/LicenseDocument>',
                                                        'ref': 'X1'},
                                                       {'comments': ['A statement about the intellectual property '
                                                                     'rights (IPR) held in or over a resource, a '
                                                                     'legal document giving official permission to '
                                                                     'do something with a resource, or a statement '
                                                                     'about access rights.'],
                                                        'iri': 'http://purl.org/dc/terms/RightsStatement',
                                                        'kind': 'Class',
                                                        'labels': ['Rights Statement'],
                                                        'qname': '<http://purl.org/dc/terms/RightsStatement>',
                                                        'ref': 'X2'},
                                                       {'comments': ['An account of the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/description',
                                                        'kind': 'Property',
                                                        'labels': ['Description'],
                                                        'qname': '<http://purl.org/dc/terms/description>',
                                                        'ref': 'X3'},
                                                       {'comments': ['A related resource that is included either '
                                                                     'physically or logically in the described '
                                                                     'resource.'],
                                                        'iri': 'http://purl.org/dc/terms/hasPart',
                                                        'kind': 'Property',
                                                        'labels': ['Has Part'],
                                                        'qname': '<http://purl.org/dc/terms/hasPart>',
                                                        'ref': 'X4'},
                                                       {'comments': ['A related resource in which the described '
                                                                     'resource is physically or logically included.'],
                                                        'iri': 'http://purl.org/dc/terms/isPartOf',
                                                        'kind': 'Property',
                                                        'labels': ['Is Part Of'],
                                                        'qname': '<http://purl.org/dc/terms/isPartOf>',
                                                        'ref': 'X5'},
                                                       {'comments': ['Date of formal issuance of the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/issued',
                                                        'kind': 'Property',
                                                        'labels': ['Date Issued'],
                                                        'qname': '<http://purl.org/dc/terms/issued>',
                                                        'ref': 'X6'},
                                                       {'comments': ['A language of the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/language',
                                                        'kind': 'Property',
                                                        'labels': ['Language'],
                                                        'qname': '<http://purl.org/dc/terms/language>',
                                                        'ref': 'X7'},
                                                       {'comments': ['A legal document giving official permission to '
                                                                     'do something with the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/license',
                                                        'kind': 'Property',
                                                        'labels': ['License'],
                                                        'qname': '<http://purl.org/dc/terms/license>',
                                                        'ref': 'X8'},
                                                       {'comments': ['Date on which the resource was changed.'],
                                                        'iri': 'http://purl.org/dc/terms/modified',
                                                        'kind': 'Property',
                                                        'labels': ['Date Modified'],
                                                        'qname': '<http://purl.org/dc/terms/modified>',
                                                        'ref': 'X9'},
                                                       {'comments': ['Information about rights held in and over the '
                                                                     'resource.'],
                                                        'iri': 'http://purl.org/dc/terms/rights',
                                                        'kind': 'Property',
                                                        'labels': ['Rights'],
                                                        'qname': '<http://purl.org/dc/terms/rights>',
                                                        'ref': 'X10'},
                                                       {'comments': ['Spatial characteristics of the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/spatial',
                                                        'kind': 'Property',
                                                        'labels': ['Spatial Coverage'],
                                                        'qname': '<http://purl.org/dc/terms/spatial>',
                                                        'ref': 'X11'},
                                                       {'comments': ['A name given to the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/title',
                                                        'kind': 'Property',
                                                        'labels': ['Title'],
                                                        'qname': '<http://purl.org/dc/terms/title>',
                                                        'ref': 'X12'},
                                                       {'comments': ['A curated collection of metadata about '
                                                                     'resources (e.g., datasets and data services in '
                                                                     'the context of a data catalog).'],
                                                        'iri': 'http://www.w3.org/ns/dcat#Catalog',
                                                        'kind': 'Class',
                                                        'labels': ['Catalog'],
                                                        'qname': '<http://www.w3.org/ns/dcat#Catalog>',
                                                        'ref': 'X13'},
                                                       {'comments': ['A record in a data catalog, describing the '
                                                                     'registration of a single dataset or data '
                                                                     'service.'],
                                                        'iri': 'http://www.w3.org/ns/dcat#CatalogRecord',
                                                        'kind': 'Class',
                                                        'labels': ['Catalog Record'],
                                                        'qname': '<http://www.w3.org/ns/dcat#CatalogRecord>',
                                                        'ref': 'X14'},
                                                       {'comments': ['A dataset that is listed in the catalog.'],
                                                        'iri': 'http://www.w3.org/ns/dcat#dataset',
                                                        'kind': 'ObjectProperty',
                                                        'labels': ['dataset'],
                                                        'qname': '<http://www.w3.org/ns/dcat#dataset>',
                                                        'ref': 'X15'},
                                                       {'comments': ['A record describing the registration of a '
                                                                     'single dataset or data service that is part of '
                                                                     'the catalog.'],
                                                        'iri': 'http://www.w3.org/ns/dcat#record',
                                                        'kind': 'ObjectProperty',
                                                        'labels': ['record'],
                                                        'qname': '<http://www.w3.org/ns/dcat#record>',
                                                        'ref': 'X16'},
                                                       {'comments': ['The knowledge organization system (KOS) used '
                                                                     "to classify catalog's datasets."],
                                                        'iri': 'http://www.w3.org/ns/dcat#themeTaxonomy',
                                                        'kind': 'ObjectProperty',
                                                        'labels': ['theme taxonomy'],
                                                        'qname': '<http://www.w3.org/ns/dcat#themeTaxonomy>',
                                                        'ref': 'X17'},
                                                       {'comments': ['A document.'],
                                                        'iri': 'http://xmlns.com/foaf/0.1/Document',
                                                        'kind': 'Class',
                                                        'labels': ['Document'],
                                                        'qname': '<http://xmlns.com/foaf/0.1/Document>',
                                                        'ref': 'X18'},
                                                       {'comments': ['This axiom needed so that Protege loads DCAT 3 '
                                                                     'without errors.'],
                                                        'iri': 'http://xmlns.com/foaf/0.1/homepage',
                                                        'kind': 'ObjectProperty',
                                                        'labels': ['homepage'],
                                                        'qname': '<http://xmlns.com/foaf/0.1/homepage>',
                                                        'ref': 'X19'}],
                                          'facts': []},
                             'focus': {'kind': 'CLASS', 'ref': 'A2', 'uri': 'http://www.w3.org/ns/dcat#Dataset'},
                             'unresolved_mentions': [{'expected_kind': 'CLASS',
                                                      'mention_id': 'C12.M3',
                                                      'text': 'URL'}]},
                 'replies': [{'feedback': None,
                              'reply': '{"status":"SEMANTIC_GAP","gaps":[{"kind":"MISSING_TERM","mention":"C12.M3","phrase":"URL","role":"class","nominated":[],"detail":"The '
                                       'constraint requires a class representing an identifier URL, which is not '
                                       'among the authorized terms."}]}',
                              'retry_kind': None}],
                 'source': {'file': 'experiments/point12/expanded/runs/nl2-c08/cases/dcat-15/trace/events.jsonl',
                            'model_io_lines': [192],
                            'step_id': 'S000265'}},
 'dcat-15/C14': {'error': None,
                 'final_context_attempt': False,
                 'first_outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                 'ground_steps': 1,
                 'logical_operator': None,
                 'outcome': 'DIRECT_SYNTHESIS_REQUIRED',
                 'output': {'expression': {'condition_text': 'At most one modified date may be provided, and each '
                                                             'provided value must be formatted strictly as a date or '
                                                             'a date‑time value.',
                                           'kind': 'COMPLEX_CONDITION',
                                           'mention_ids': ['C14.M1'],
                                           'mentioned_entities': [],
                                           'mentioned_properties': ['http://purl.org/dc/terms/modified'],
                                           'supporting_fact_ids': []},
                            'focus': {'entity_iri': 'http://purl.org/dc/terms/modified',
                                      'mention_id': 'C14.M1',
                                      'origin': 'EXPLICIT_MENTION',
                                      'supporting_fact_ids': [],
                                      'target_kind': 'SUBJECTS_OF'},
                            'gaps': None,
                            'immaterial_mentions': None,
                            'reason': {'detail': 'The constraint requires a per‑value datatype restriction (date or '
                                                 'date‑time) combined with a cardinality limit, which cannot be '
                                                 'expressed with the available expression kinds.',
                                       'reason_code': 'unsupported_semantics'},
                            'status': 'DIRECT_SYNTHESIS_REQUIRED'},
                 'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                   'kind': 'Property',
                                                   'labels': ['Date Modified'],
                                                   'mentions': [{'mention_id': 'C14.M1', 'text': 'modified date'}],
                                                   'qname': '<http://purl.org/dc/terms/modified>',
                                                   'ref': 'A1',
                                                   'uri': 'http://purl.org/dc/terms/modified'}],
                             'configured_properties': [],
                             'constraint': {'constraint_id': 'C14',
                                            'logical_operator': None,
                                            'source_requirement': 'When defining a Catalog, which serves as a '
                                                                  'curated collection of metadata about resources, '
                                                                  'several constraints apply.   The catalog must '
                                                                  'include at least one title and at least one '
                                                                  'description, both provided as text. It is also '
                                                                  'required to specify exactly one publisher '
                                                                  'responsible for making the resource available, '
                                                                  'which must be provided as a specific identifier '
                                                                  'URL. Furthermore, the catalog must list at least '
                                                                  'one dataset. If you choose to record the dates '
                                                                  'when the catalog was formally issued or last '
                                                                  'modified, you may provide at most one of each, '
                                                                  'and they must be formatted strictly as either a '
                                                                  'date or a date-time value.   The catalog can be '
                                                                  'structured hierarchically, meaning it may be '
                                                                  'included in at most one parent catalog, while any '
                                                                  'parts of a catalog must also be catalogs. It may '
                                                                  'also include catalog records that describe the '
                                                                  'registration of individual datasets or data '
                                                                  'services.   For legal and informational purposes, '
                                                                  'the catalog can link to at most one license '
                                                                  'document giving official permission for its use, '
                                                                  'at most one rights statement detailing '
                                                                  'intellectual property rights, and at most one '
                                                                  'homepage document. Finally, any specified '
                                                                  'languages, spatial coverage characteristics, or '
                                                                  'theme taxonomies used to classify the datasets '
                                                                  'must be provided as specific identifier URLs.  '
                                                                  'Any violation of the specified constraints '
                                                                  'results in a validation error with severity level '
                                                                  'Violation',
                                            'text': 'At most one modified date may be provided, and it must be '
                                                    'formatted strictly as a date or a date-time value.'},
                             'domain_context': None,
                             'evidence': {'entities': [{'comments': ['Date on which the resource was changed.'],
                                                        'iri': 'http://purl.org/dc/terms/modified',
                                                        'kind': 'Property',
                                                        'labels': ['Date Modified'],
                                                        'qname': '<http://purl.org/dc/terms/modified>',
                                                        'ref': 'A1'},
                                                       {'comments': ['A legal document giving official permission to '
                                                                     'do something with a resource.'],
                                                        'iri': 'http://purl.org/dc/terms/LicenseDocument',
                                                        'kind': 'Class',
                                                        'labels': ['License Document'],
                                                        'qname': '<http://purl.org/dc/terms/LicenseDocument>',
                                                        'ref': 'X1'},
                                                       {'comments': ['A statement about the intellectual property '
                                                                     'rights (IPR) held in or over a resource, a '
                                                                     'legal document giving official permission to '
                                                                     'do something with a resource, or a statement '
                                                                     'about access rights.'],
                                                        'iri': 'http://purl.org/dc/terms/RightsStatement',
                                                        'kind': 'Class',
                                                        'labels': ['Rights Statement'],
                                                        'qname': '<http://purl.org/dc/terms/RightsStatement>',
                                                        'ref': 'X2'},
                                                       {'comments': ['An account of the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/description',
                                                        'kind': 'Property',
                                                        'labels': ['Description'],
                                                        'qname': '<http://purl.org/dc/terms/description>',
                                                        'ref': 'X3'},
                                                       {'comments': ['A related resource that is included either '
                                                                     'physically or logically in the described '
                                                                     'resource.'],
                                                        'iri': 'http://purl.org/dc/terms/hasPart',
                                                        'kind': 'Property',
                                                        'labels': ['Has Part'],
                                                        'qname': '<http://purl.org/dc/terms/hasPart>',
                                                        'ref': 'X4'},
                                                       {'comments': ['A related resource in which the described '
                                                                     'resource is physically or logically included.'],
                                                        'iri': 'http://purl.org/dc/terms/isPartOf',
                                                        'kind': 'Property',
                                                        'labels': ['Is Part Of'],
                                                        'qname': '<http://purl.org/dc/terms/isPartOf>',
                                                        'ref': 'X5'},
                                                       {'comments': ['Date of formal issuance of the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/issued',
                                                        'kind': 'Property',
                                                        'labels': ['Date Issued'],
                                                        'qname': '<http://purl.org/dc/terms/issued>',
                                                        'ref': 'X6'},
                                                       {'comments': ['A language of the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/language',
                                                        'kind': 'Property',
                                                        'labels': ['Language'],
                                                        'qname': '<http://purl.org/dc/terms/language>',
                                                        'ref': 'X7'},
                                                       {'comments': ['A legal document giving official permission to '
                                                                     'do something with the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/license',
                                                        'kind': 'Property',
                                                        'labels': ['License'],
                                                        'qname': '<http://purl.org/dc/terms/license>',
                                                        'ref': 'X8'},
                                                       {'comments': ['An entity responsible for making the resource '
                                                                     'available.'],
                                                        'iri': 'http://purl.org/dc/terms/publisher',
                                                        'kind': 'Property',
                                                        'labels': ['Publisher'],
                                                        'qname': '<http://purl.org/dc/terms/publisher>',
                                                        'ref': 'X9'},
                                                       {'comments': ['Information about rights held in and over the '
                                                                     'resource.'],
                                                        'iri': 'http://purl.org/dc/terms/rights',
                                                        'kind': 'Property',
                                                        'labels': ['Rights'],
                                                        'qname': '<http://purl.org/dc/terms/rights>',
                                                        'ref': 'X10'},
                                                       {'comments': ['Spatial characteristics of the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/spatial',
                                                        'kind': 'Property',
                                                        'labels': ['Spatial Coverage'],
                                                        'qname': '<http://purl.org/dc/terms/spatial>',
                                                        'ref': 'X11'},
                                                       {'comments': ['A name given to the resource.'],
                                                        'iri': 'http://purl.org/dc/terms/title',
                                                        'kind': 'Property',
                                                        'labels': ['Title'],
                                                        'qname': '<http://purl.org/dc/terms/title>',
                                                        'ref': 'X12'},
                                                       {'comments': ['A curated collection of metadata about '
                                                                     'resources (e.g., datasets and data services in '
                                                                     'the context of a data catalog).'],
                                                        'iri': 'http://www.w3.org/ns/dcat#Catalog',
                                                        'kind': 'Class',
                                                        'labels': ['Catalog'],
                                                        'qname': '<http://www.w3.org/ns/dcat#Catalog>',
                                                        'ref': 'X13'},
                                                       {'comments': ['A record in a data catalog, describing the '
                                                                     'registration of a single dataset or data '
                                                                     'service.'],
                                                        'iri': 'http://www.w3.org/ns/dcat#CatalogRecord',
                                                        'kind': 'Class',
                                                        'labels': ['Catalog Record'],
                                                        'qname': '<http://www.w3.org/ns/dcat#CatalogRecord>',
                                                        'ref': 'X14'},
                                                       {'comments': ['A collection of data, published or curated by '
                                                                     'a single source, and available for access or '
                                                                     'download in one or more representations.'],
                                                        'iri': 'http://www.w3.org/ns/dcat#Dataset',
                                                        'kind': 'Class',
                                                        'labels': ['Dataset'],
                                                        'qname': '<http://www.w3.org/ns/dcat#Dataset>',
                                                        'ref': 'X15'},
                                                       {'comments': ['A dataset that is listed in the catalog.'],
                                                        'iri': 'http://www.w3.org/ns/dcat#dataset',
                                                        'kind': 'ObjectProperty',
                                                        'labels': ['dataset'],
                                                        'qname': '<http://www.w3.org/ns/dcat#dataset>',
                                                        'ref': 'X16'},
                                                       {'comments': ['A record describing the registration of a '
                                                                     'single dataset or data service that is part of '
                                                                     'the catalog.'],
                                                        'iri': 'http://www.w3.org/ns/dcat#record',
                                                        'kind': 'ObjectProperty',
                                                        'labels': ['record'],
                                                        'qname': '<http://www.w3.org/ns/dcat#record>',
                                                        'ref': 'X17'},
                                                       {'comments': ['The knowledge organization system (KOS) used '
                                                                     "to classify catalog's datasets."],
                                                        'iri': 'http://www.w3.org/ns/dcat#themeTaxonomy',
                                                        'kind': 'ObjectProperty',
                                                        'labels': ['theme taxonomy'],
                                                        'qname': '<http://www.w3.org/ns/dcat#themeTaxonomy>',
                                                        'ref': 'X18'},
                                                       {'comments': ['A document.'],
                                                        'iri': 'http://xmlns.com/foaf/0.1/Document',
                                                        'kind': 'Class',
                                                        'labels': ['Document'],
                                                        'qname': '<http://xmlns.com/foaf/0.1/Document>',
                                                        'ref': 'X19'},
                                                       {'comments': ['This axiom needed so that Protege loads DCAT 3 '
                                                                     'without errors.'],
                                                        'iri': 'http://xmlns.com/foaf/0.1/homepage',
                                                        'kind': 'ObjectProperty',
                                                        'labels': ['homepage'],
                                                        'qname': '<http://xmlns.com/foaf/0.1/homepage>',
                                                        'ref': 'X20'}],
                                          'facts': []},
                             'focus': {'kind': 'SUBJECTS_OF',
                                       'ref': 'A1',
                                       'uri': 'http://purl.org/dc/terms/modified'},
                             'unresolved_mentions': [{'expected_kind': 'CLASS',
                                                      'mention_id': 'C14.M2',
                                                      'text': 'date'},
                                                     {'expected_kind': 'CLASS',
                                                      'mention_id': 'C14.M3',
                                                      'text': 'date-time value'}]},
                 'replies': [{'feedback': None,
                              'reply': '{"status":"DIRECT_SYNTHESIS_REQUIRED","reason_code":"unsupported_semantics","detail":"The '
                                       'constraint requires a per‑value datatype restriction (date or date‑time) '
                                       'combined with a cardinality limit, which cannot be expressed with the '
                                       'available expression '
                                       'kinds.","expression":{"kind":"COMPLEX_CONDITION","condition":"At most one '
                                       'modified date may be provided, and each provided value must be formatted '
                                       'strictly as a date or a date‑time '
                                       'value.","mentioned_properties":["A1"],"mentioned_entities":[],"values":[]}}',
                              'retry_kind': None}],
                 'source': {'file': 'experiments/point12/expanded/runs/nl2-c08/cases/dcat-15/trace/events.jsonl',
                            'model_io_lines': [112],
                            'step_id': 'S000093'}},
 'dcat-16/C2': {'error': None,
                'final_context_attempt': False,
                'first_outcome': 'GROUNDED',
                'ground_steps': 1,
                'logical_operator': None,
                'outcome': 'GROUNDED',
                'output': {'expression': {'kind': 'LOGICAL',
                                          'mention_ids': [],
                                          'operands': [{'kind': 'CARDINALITY',
                                                        'max_count': 1,
                                                        'mention_ids': [],
                                                        'min_count': 1,
                                                        'path': {'steps': [{'inverse': False,
                                                                            'mention_id': 'C2.M1',
                                                                            'property_iri': 'http://xmlns.com/foaf/0.1/primaryTopic',
                                                                            'supporting_fact_ids': []}]},
                                                        'supporting_fact_ids': []},
                                                       {'class_iri': 'http://www.w3.org/ns/dcat#Dataset',
                                                        'kind': 'VALUE_TYPE',
                                                        'mention_ids': ['C2.M2'],
                                                        'path': {'steps': [{'inverse': False,
                                                                            'mention_id': 'C2.M1',
                                                                            'property_iri': 'http://xmlns.com/foaf/0.1/primaryTopic',
                                                                            'supporting_fact_ids': []}]},
                                                        'supporting_fact_ids': [],
                                                        'value_kind': 'CLASS'}],
                                          'operator': 'AND',
                                          'supporting_fact_ids': []},
                           'focus': {'entity_iri': 'http://www.w3.org/ns/dcat#Dataset',
                                     'mention_id': 'C2.M2',
                                     'origin': 'EXPLICIT_MENTION',
                                     'supporting_fact_ids': [],
                                     'target_kind': 'CLASS'},
                           'gaps': None,
                           'immaterial_mentions': None,
                           'reason': None,
                           'status': 'GROUNDED'},
                'payload': {'authorized_terms': [{'entity_types': ['object_property'],
                                                  'kind': 'ObjectProperty',
                                                  'labels': ['primary topic'],
                                                  'mentions': [{'mention_id': 'C2.M1', 'text': 'primary topic'}],
                                                  'qname': '<http://xmlns.com/foaf/0.1/primaryTopic>',
                                                  'ref': 'A1',
                                                  'uri': 'http://xmlns.com/foaf/0.1/primaryTopic'},
                                                 {'entity_types': ['class'],
                                                  'kind': 'Class',
                                                  'labels': ['Dataset'],
                                                  'mentions': [{'mention_id': 'C2.M2', 'text': 'dataset'}],
                                                  'qname': '<http://www.w3.org/ns/dcat#Dataset>',
                                                  'ref': 'A2',
                                                  'uri': 'http://www.w3.org/ns/dcat#Dataset'}],
                            'configured_properties': [],
                            'constraint': {'constraint_id': 'C2',
                                           'logical_operator': None,
                                           'source_requirement': 'For a Catalog Record, which describes the '
                                                                 'registration of a single dataset or data service '
                                                                 'within a data catalog, several strict curation '
                                                                 'rules must be followed. The record must specify '
                                                                 'exactly one primary topic, which must be '
                                                                 'categorized as a dataset. Additionally, it '
                                                                 'requires exactly one modification date indicating '
                                                                 'when the resource was changed, formatted strictly '
                                                                 'as either a date or a date-time value. The record '
                                                                 'may optionally include a single formal issuance '
                                                                 'date using the same date or date-time formatting. '
                                                                 'If the record is derived from a related resource, '
                                                                 'it may link to at most one source, which must '
                                                                 'itself be another catalog record. To indicate its '
                                                                 'workflow status, the record may provide at most '
                                                                 'one direct link to a defined concept. Furthermore, '
                                                                 'it may specify at most one established standard to '
                                                                 'which it conforms, represented as either an '
                                                                 'internal nested record or a direct link. Any '
                                                                 'titles given to the resource must be provided as '
                                                                 'literal text values, and any specified languages '
                                                                 'must be categorized as linguistic systems. Any '
                                                                 'violation of these constraints results in a '
                                                                 'validation error with severity level Violation.',
                                           'text': 'The primary topic must be categorized as a dataset.'},
                            'domain_context': None,
                            'evidence': {'entities': [{'comments': ['A collection of data, published or curated by a '
                                                                    'single source, and available for access or '
                                                                    'download in one or more representations.'],
                                                       'iri': 'http://www.w3.org/ns/dcat#Dataset',
                                                       'kind': 'Class',
                                                       'labels': ['Dataset'],
                                                       'qname': '<http://www.w3.org/ns/dcat#Dataset>',
                                                       'ref': 'A2'},
                                                      {'comments': ['This axiom needed so that Protege loads DCAT 3 '
                                                                    'without errors.'],
                                                       'iri': 'http://xmlns.com/foaf/0.1/primaryTopic',
                                                       'kind': 'ObjectProperty',
                                                       'labels': ['primary topic'],
                                                       'qname': '<http://xmlns.com/foaf/0.1/primaryTopic>',
                                                       'ref': 'A1'},
                                                      {'comments': ['A system of signs, symbols, sounds, gestures, '
                                                                    'or rules used in communication.'],
                                                       'iri': 'http://purl.org/dc/terms/LinguisticSystem',
                                                       'kind': 'Class',
                                                       'labels': ['Linguistic System'],
                                                       'qname': '<http://purl.org/dc/terms/LinguisticSystem>',
                                                       'ref': 'X1'},
                                                      {'comments': ['A reference point against which other things '
                                                                    'can be evaluated or compared.'],
                                                       'iri': 'http://purl.org/dc/terms/Standard',
                                                       'kind': 'Class',
                                                       'labels': ['Standard'],
                                                       'qname': '<http://purl.org/dc/terms/Standard>',
                                                       'ref': 'X2'},
                                                      {'comments': ['An established standard to which the described '
                                                                    'resource conforms.'],
                                                       'iri': 'http://purl.org/dc/terms/conformsTo',
                                                       'kind': 'Property',
                                                       'labels': ['Conforms To'],
                                                       'qname': '<http://purl.org/dc/terms/conformsTo>',
                                                       'ref': 'X3'},
                                                      {'comments': ['Date of formal issuance of the resource.'],
                                                       'iri': 'http://purl.org/dc/terms/issued',
                                                       'kind': 'Property',
                                                       'labels': ['Date Issued'],
                                                       'qname': '<http://purl.org/dc/terms/issued>',
                                                       'ref': 'X4'},
                                                      {'comments': ['A language of the resource.'],
                                                       'iri': 'http://purl.org/dc/terms/language',
                                                       'kind': 'Property',
                                                       'labels': ['Language'],
                                                       'qname': '<http://purl.org/dc/terms/language>',
                                                       'ref': 'X5'},
                                                      {'comments': ['Date on which the resource was changed.'],
                                                       'iri': 'http://purl.org/dc/terms/modified',
                                                       'kind': 'Property',
                                                       'labels': ['Date Modified'],
                                                       'qname': '<http://purl.org/dc/terms/modified>',
                                                       'ref': 'X6'},
                                                      {'comments': ['A related resource from which the described '
                                                                    'resource is derived.'],
                                                       'iri': 'http://purl.org/dc/terms/source',
                                                       'kind': 'Property',
                                                       'labels': ['Source'],
                                                       'qname': '<http://purl.org/dc/terms/source>',
                                                       'ref': 'X7'},
                                                      {'comments': ['A name given to the resource.'],
                                                       'iri': 'http://purl.org/dc/terms/title',
                                                       'kind': 'Property',
                                                       'labels': ['Title'],
                                                       'qname': '<http://purl.org/dc/terms/title>',
                                                       'ref': 'X8'},
                                                      {'comments': ['An idea or notion; a unit of thought.'],
                                                       'iri': 'http://www.w3.org/2004/02/skos/core#Concept',
                                                       'kind': 'Class',
                                                       'labels': ['Concept'],
                                                       'qname': '<http://www.w3.org/2004/02/skos/core#Concept>',
                                                       'ref': 'X9'},
                                                      {'comments': ['Links to the status of the Asset or Asset '
                                                                    'Distribution in the context of a particular '
                                                                    'workflow process. Since Status is defined using '
                                                                    'a skos:Concept, that is the defined range for '
                                                                    'this property.'],
                                                       'iri': 'http://www.w3.org/ns/adms#status',
                                                       'kind': 'ObjectProperty',
                                                       'labels': ['status'],
                                                       'qname': '<http://www.w3.org/ns/adms#status>',
                                                       'ref': 'X10'},
                                                      {'comments': ['A record in a data catalog, describing the '
                                                                    'registration of a single dataset or data '
                                                                    'service.'],
                                                       'iri': 'http://www.w3.org/ns/dcat#CatalogRecord',
                                                       'kind': 'Class',
                                                       'labels': ['Catalog Record'],
                                                       'qname': '<http://www.w3.org/ns/dcat#CatalogRecord>',
                                                       'ref': 'X11'}],
                                         'facts': []},
                            'focus': {'kind': 'CLASS', 'ref': 'A2', 'uri': 'http://www.w3.org/ns/dcat#Dataset'}},
                'replies': [{'feedback': None,
                             'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A1","inverse":false}],"min_count":1,"max_count":1},{"kind":"VALUE_TYPE","path":[{"property":"A1","inverse":false}],"class":"A2"}]}}',
                             'retry_kind': None}],
                'source': {'file': 'experiments/point12/expanded/runs/nl2-c03/cases/dcat-16/trace/events.jsonl',
                           'model_io_lines': [61],
                           'step_id': 'S000047'}},
 'dcat-16/C4': {'error': {'message': 'expression: a COMPLEX_CONDITION lists the terms it involves',
                          'scope': 'CONSTRAINT',
                          'type': 'invalid_schema'},
                'final_context_attempt': False,
                'first_outcome': 'operational_failure',
                'ground_steps': 1,
                'logical_operator': None,
                'outcome': 'operational_failure',
                'output': {'expression': None,
                           'focus': None,
                           'gaps': None,
                           'immaterial_mentions': None,
                           'reason': None,
                           'status': None},
                'payload': {'authorized_terms': [{'entity_types': ['rdf_property'],
                                                  'kind': 'Property',
                                                  'labels': ['Date Modified'],
                                                  'mentions': [{'mention_id': 'C4.M1', 'text': 'modification date'}],
                                                  'qname': '<http://purl.org/dc/terms/modified>',
                                                  'ref': 'A1',
                                                  'uri': 'http://purl.org/dc/terms/modified'}],
                            'configured_properties': [],
                            'constraint': {'constraint_id': 'C4',
                                           'logical_operator': None,
                                           'source_requirement': 'For a Catalog Record, which describes the '
                                                                 'registration of a single dataset or data service '
                                                                 'within a data catalog, several strict curation '
                                                                 'rules must be followed. The record must specify '
                                                                 'exactly one primary topic, which must be '
                                                                 'categorized as a dataset. Additionally, it '
                                                                 'requires exactly one modification date indicating '
                                                                 'when the resource was changed, formatted strictly '
                                                                 'as either a date or a date-time value. The record '
                                                                 'may optionally include a single formal issuance '
                                                                 'date using the same date or date-time formatting. '
                                                                 'If the record is derived from a related resource, '
                                                                 'it may link to at most one source, which must '
                                                                 'itself be another catalog record. To indicate its '
                                                                 'workflow status, the record may provide at most '
                                                                 'one direct link to a defined concept. Furthermore, '
                                                                 'it may specify at most one established standard to '
                                                                 'which it conforms, represented as either an '
                                                                 'internal nested record or a direct link. Any '
                                                                 'titles given to the resource must be provided as '
                                                                 'literal text values, and any specified languages '
                                                                 'must be categorized as linguistic systems. Any '
                                                                 'violation of these constraints results in a '
                                                                 'validation error with severity level Violation.',
                                           'text': 'The modification date must be formatted strictly as either a '
                                                   'date or a date-time value.'},
                            'domain_context': None,
                            'evidence': {'entities': [{'comments': ['Date on which the resource was changed.'],
                                                       'iri': 'http://purl.org/dc/terms/modified',
                                                       'kind': 'Property',
                                                       'labels': ['Date Modified'],
                                                       'qname': '<http://purl.org/dc/terms/modified>',
                                                       'ref': 'A1'},
                                                      {'comments': ['A system of signs, symbols, sounds, gestures, '
                                                                    'or rules used in communication.'],
                                                       'iri': 'http://purl.org/dc/terms/LinguisticSystem',
                                                       'kind': 'Class',
                                                       'labels': ['Linguistic System'],
                                                       'qname': '<http://purl.org/dc/terms/LinguisticSystem>',
                                                       'ref': 'X1'},
                                                      {'comments': ['A reference point against which other things '
                                                                    'can be evaluated or compared.'],
                                                       'iri': 'http://purl.org/dc/terms/Standard',
                                                       'kind': 'Class',
                                                       'labels': ['Standard'],
                                                       'qname': '<http://purl.org/dc/terms/Standard>',
                                                       'ref': 'X2'},
                                                      {'comments': ['An established standard to which the described '
                                                                    'resource conforms.'],
                                                       'iri': 'http://purl.org/dc/terms/conformsTo',
                                                       'kind': 'Property',
                                                       'labels': ['Conforms To'],
                                                       'qname': '<http://purl.org/dc/terms/conformsTo>',
                                                       'ref': 'X3'},
                                                      {'comments': ['Date of formal issuance of the resource.'],
                                                       'iri': 'http://purl.org/dc/terms/issued',
                                                       'kind': 'Property',
                                                       'labels': ['Date Issued'],
                                                       'qname': '<http://purl.org/dc/terms/issued>',
                                                       'ref': 'X4'},
                                                      {'comments': ['A language of the resource.'],
                                                       'iri': 'http://purl.org/dc/terms/language',
                                                       'kind': 'Property',
                                                       'labels': ['Language'],
                                                       'qname': '<http://purl.org/dc/terms/language>',
                                                       'ref': 'X5'},
                                                      {'comments': ['A related resource from which the described '
                                                                    'resource is derived.'],
                                                       'iri': 'http://purl.org/dc/terms/source',
                                                       'kind': 'Property',
                                                       'labels': ['Source'],
                                                       'qname': '<http://purl.org/dc/terms/source>',
                                                       'ref': 'X6'},
                                                      {'comments': ['A name given to the resource.'],
                                                       'iri': 'http://purl.org/dc/terms/title',
                                                       'kind': 'Property',
                                                       'labels': ['Title'],
                                                       'qname': '<http://purl.org/dc/terms/title>',
                                                       'ref': 'X7'},
                                                      {'comments': ['An idea or notion; a unit of thought.'],
                                                       'iri': 'http://www.w3.org/2004/02/skos/core#Concept',
                                                       'kind': 'Class',
                                                       'labels': ['Concept'],
                                                       'qname': '<http://www.w3.org/2004/02/skos/core#Concept>',
                                                       'ref': 'X8'},
                                                      {'comments': ['Links to the status of the Asset or Asset '
                                                                    'Distribution in the context of a particular '
                                                                    'workflow process. Since Status is defined using '
                                                                    'a skos:Concept, that is the defined range for '
                                                                    'this property.'],
                                                       'iri': 'http://www.w3.org/ns/adms#status',
                                                       'kind': 'ObjectProperty',
                                                       'labels': ['status'],
                                                       'qname': '<http://www.w3.org/ns/adms#status>',
                                                       'ref': 'X9'},
                                                      {'comments': ['A record in a data catalog, describing the '
                                                                    'registration of a single dataset or data '
                                                                    'service.'],
                                                       'iri': 'http://www.w3.org/ns/dcat#CatalogRecord',
                                                       'kind': 'Class',
                                                       'labels': ['Catalog Record'],
                                                       'qname': '<http://www.w3.org/ns/dcat#CatalogRecord>',
                                                       'ref': 'X10'},
                                                      {'comments': ['A collection of data, published or curated by a '
                                                                    'single source, and available for access or '
                                                                    'download in one or more representations.'],
                                                       'iri': 'http://www.w3.org/ns/dcat#Dataset',
                                                       'kind': 'Class',
                                                       'labels': ['Dataset'],
                                                       'qname': '<http://www.w3.org/ns/dcat#Dataset>',
                                                       'ref': 'X11'},
                                                      {'comments': ['This axiom needed so that Protege loads DCAT 3 '
                                                                    'without errors.'],
                                                       'iri': 'http://xmlns.com/foaf/0.1/primaryTopic',
                                                       'kind': 'ObjectProperty',
                                                       'labels': ['primary topic'],
                                                       'qname': '<http://xmlns.com/foaf/0.1/primaryTopic>',
                                                       'ref': 'X12'}],
                                         'facts': []},
                            'focus': {'kind': 'SUBJECTS_OF', 'ref': 'A1', 'uri': 'http://purl.org/dc/terms/modified'},
                            'unresolved_mentions': [{'expected_kind': 'CLASS', 'mention_id': 'C4.M2', 'text': 'date'},
                                                    {'expected_kind': 'CLASS',
                                                     'mention_id': 'C4.M3',
                                                     'text': 'date-time'}]},
                'replies': [{'feedback': None,
                             'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"OR","operands":[{"kind":"VALUE_TYPE","path":[],"datatype":"DATE"},{"kind":"VALUE_TYPE","path":[],"datatype":"DATETIME"}]}}',
                             'retry_kind': None},
                            {'feedback': 'Your previous reply could not be used: the constraint has no logical '
                                         "operator, so its root cannot be OR; a prohibition is max_count 0 or '!='\n"
                                         'Reply again with ONLY the JSON object described above, without markdown '
                                         'fences or commentary.',
                             'reply': '{"status":"DIRECT_SYNTHESIS_REQUIRED","reason_code":"unsupported_semantics","detail":"The '
                                      'constraint requires the modification date to be either a date or a date-time '
                                      'datatype, which cannot be expressed with the available expression '
                                      'kinds.","expression":{"kind":"COMPLEX_CONDITION","condition":"The value of '
                                      'the focus (dc:modified) must have datatype date or '
                                      'dateTime.","mentioned_properties":[],"mentioned_entities":[],"values":[]}}',
                             'retry_kind': 'repair'}],
                'source': {'file': 'experiments/point12/expanded/runs/nl2-c03/cases/dcat-16/trace/events.jsonl',
                           'model_io_lines': [63, 64],
                           'step_id': 'S000049'}},
 'epo-1/C6': {'error': None,
              'final_context_attempt': False,
              'first_outcome': 'SEMANTIC_GAP',
              'ground_steps': 2,
              'logical_operator': None,
              'outcome': 'GROUNDED',
              'output': {'expression': {'kind': 'LOGICAL',
                                        'mention_ids': [],
                                        'operands': [{'kind': 'CARDINALITY',
                                                      'max_count': 1,
                                                      'mention_ids': [],
                                                      'min_count': 1,
                                                      'path': {'steps': [{'inverse': False,
                                                                          'mention_id': 'C6.M3',
                                                                          'property_iri': 'http://data.europa.eu/a4g/ontology#concernsProcedure',
                                                                          'supporting_fact_ids': []}]},
                                                      'supporting_fact_ids': []},
                                                     {'class_iri': 'http://data.europa.eu/a4g/ontology#Procedure',
                                                      'kind': 'VALUE_TYPE',
                                                      'mention_ids': ['C6.M2'],
                                                      'path': {'steps': [{'inverse': False,
                                                                          'mention_id': 'C6.M3',
                                                                          'property_iri': 'http://data.europa.eu/a4g/ontology#concernsProcedure',
                                                                          'supporting_fact_ids': []}]},
                                                      'supporting_fact_ids': [],
                                                      'value_kind': 'CLASS'}],
                                        'operator': 'AND',
                                        'supporting_fact_ids': []},
                         'focus': {'entity_iri': 'http://data.europa.eu/a4g/ontology#ESPDRequest',
                                   'mention_id': 'C6.M1',
                                   'origin': 'EXPLICIT_MENTION',
                                   'supporting_fact_ids': [],
                                   'target_kind': 'CLASS'},
                         'gaps': None,
                         'immaterial_mentions': None,
                         'reason': None,
                         'status': 'GROUNDED'},
              'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                'kind': 'Class',
                                                'labels': ['ESPD Request'],
                                                'mentions': [{'mention_id': 'C6.M1', 'text': 'request'}],
                                                'qname': '<http://data.europa.eu/a4g/ontology#ESPDRequest>',
                                                'ref': 'A1',
                                                'uri': 'http://data.europa.eu/a4g/ontology#ESPDRequest'},
                                               {'entity_types': ['object_property'],
                                                'kind': 'ObjectProperty',
                                                'labels': ['concerns Procedure'],
                                                'mentions': [{'mention_id': 'C6.M3', 'text': 'concern'}],
                                                'qname': '<http://data.europa.eu/a4g/ontology#concernsProcedure>',
                                                'ref': 'A2',
                                                'uri': 'http://data.europa.eu/a4g/ontology#concernsProcedure'},
                                               {'entity_types': ['class'],
                                                'kind': 'Class',
                                                'labels': ['Procedure'],
                                                'mentions': [{'mention_id': 'C6.M2', 'text': 'Procedure'}],
                                                'qname': '<http://data.europa.eu/a4g/ontology#Procedure>',
                                                'ref': 'A3',
                                                'uri': 'http://data.europa.eu/a4g/ontology#Procedure'}],
                          'configured_properties': [],
                          'constraint': {'constraint_id': 'C6',
                                         'logical_operator': None,
                                         'source_requirement': 'When curating an ESPD Request, which is a document '
                                                               'issued by a buyer defining how the exclusion grounds '
                                                               'and selection criteria should be addressed in a '
                                                               'European Single Procurement Document for a specific '
                                                               'procurement, several strict relationships must be '
                                                               'established. The request must concern exactly one '
                                                               'Procedure, representing the legally defined set of '
                                                               'administrative activities conducted to conclude one '
                                                               'or more contracts, and this relationship must be '
                                                               'provided as a specific identifier URL. Furthermore, '
                                                               'the request must specify at least one Procurement '
                                                               'Criterion to be used, which must also be linked via '
                                                               'a specific identifier URL. Finally, the ESPD Request '
                                                               'may refer to a Notice, which is a document published '
                                                               'by the buyer about market opportunities and results, '
                                                               'and any such reference must similarly be recorded '
                                                               'using a specific identifier URL.',
                                         'text': 'The request must concern exactly one Procedure.'},
                          'domain_context': None,
                          'evidence': {'entities': [{'comments': ['A document issued by a Buyer defining how the '
                                                                  'Exclusion Grounds and the Selection Criteria '
                                                                  'should be addressed in an European Single '
                                                                  'Procurement Document for a specific procurement.'],
                                                     'iri': 'http://data.europa.eu/a4g/ontology#ESPDRequest',
                                                     'kind': 'Class',
                                                     'labels': ['ESPD Request'],
                                                     'qname': '<http://data.europa.eu/a4g/ontology#ESPDRequest>',
                                                     'ref': 'A1'},
                                                    {'comments': ['A legally defined set of administrative '
                                                                  'activities conducted to conclude one or more '
                                                                  'Contracts. Additional Information The Procedure '
                                                                  'is categorised in the law according to different '
                                                                  'rules determining whether the Procedure is Open, '
                                                                  'Restricted, Negotiated with or without publicity, '
                                                                  'etc. (see Procedure Type).'],
                                                     'iri': 'http://data.europa.eu/a4g/ontology#Procedure',
                                                     'kind': 'Class',
                                                     'labels': ['Procedure'],
                                                     'qname': '<http://data.europa.eu/a4g/ontology#Procedure>',
                                                     'ref': 'A3'},
                                                    {'comments': ['Relates to Procedure.'],
                                                     'iri': 'http://data.europa.eu/a4g/ontology#concernsProcedure',
                                                     'kind': 'ObjectProperty',
                                                     'labels': ['concerns Procedure'],
                                                     'qname': '<http://data.europa.eu/a4g/ontology#concernsProcedure>',
                                                     'ref': 'A2'},
                                                    {'comments': ['Document published by the Buyer about market '
                                                                  'opportunities and results.'],
                                                     'iri': 'http://data.europa.eu/a4g/ontology#Notice',
                                                     'kind': 'Class',
                                                     'labels': ['Notice'],
                                                     'qname': '<http://data.europa.eu/a4g/ontology#Notice>',
                                                     'ref': 'X1'},
                                                    {'comments': ['A criterion specific to Procurement.'],
                                                     'iri': 'http://data.europa.eu/a4g/ontology#ProcurementCriterion',
                                                     'kind': 'Class',
                                                     'labels': ['Procurement Criterion'],
                                                     'qname': '<http://data.europa.eu/a4g/ontology#ProcurementCriterion>',
                                                     'ref': 'X2'},
                                                    {'comments': ['Reference to a Notice.'],
                                                     'iri': 'http://data.europa.eu/a4g/ontology#refersToNotice',
                                                     'kind': 'ObjectProperty',
                                                     'labels': ['refers To Notice'],
                                                     'qname': '<http://data.europa.eu/a4g/ontology#refersToNotice>',
                                                     'ref': 'X3'},
                                                    {'comments': ['Relation indicating the Procurement Criterion to '
                                                                  'be used.'],
                                                     'iri': 'http://data.europa.eu/a4g/ontology#specifiesProcurementCriterion',
                                                     'kind': 'ObjectProperty',
                                                     'labels': ['specifies Procurement Criterion'],
                                                     'qname': '<http://data.europa.eu/a4g/ontology#specifiesProcurementCriterion>',
                                                     'ref': 'X4'}],
                                       'facts': []},
                          'focus': {'kind': 'CLASS',
                                    'ref': 'A1',
                                    'uri': 'http://data.europa.eu/a4g/ontology#ESPDRequest'}},
              'replies': [{'feedback': None,
                           'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":1},{"kind":"VALUE_TYPE","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"class":"A3"}]}}',
                           'retry_kind': None}],
              'source': {'file': 'experiments/point12/expanded/runs/nl2-c04/cases/epo-1/trace/events.jsonl',
                         'model_io_lines': [66],
                         'step_id': 'S000069'}},
 'epo-35/C2': {'error': None,
               'final_context_attempt': False,
               'first_outcome': 'SEMANTIC_GAP',
               'ground_steps': 2,
               'logical_operator': None,
               'outcome': 'GROUNDED',
               'output': {'expression': {'kind': 'LOGICAL',
                                         'mention_ids': [],
                                         'operands': [{'kind': 'CARDINALITY',
                                                       'max_count': 1,
                                                       'mention_ids': [],
                                                       'min_count': 1,
                                                       'path': {'steps': [{'inverse': False,
                                                                           'mention_id': 'C2.M3',
                                                                           'property_iri': 'http://data.europa.eu/a4g/ontology#specifiesBuyer',
                                                                           'supporting_fact_ids': []}]},
                                                       'supporting_fact_ids': []},
                                                      {'class_iri': 'http://data.europa.eu/a4g/ontology#Buyer',
                                                       'kind': 'VALUE_TYPE',
                                                       'mention_ids': ['C2.M2'],
                                                       'path': {'steps': [{'inverse': False,
                                                                           'mention_id': 'C2.M3',
                                                                           'property_iri': 'http://data.europa.eu/a4g/ontology#specifiesBuyer',
                                                                           'supporting_fact_ids': []}]},
                                                       'supporting_fact_ids': [],
                                                       'value_kind': 'CLASS'}],
                                         'operator': 'AND',
                                         'supporting_fact_ids': []},
                          'focus': {'entity_iri': 'http://data.europa.eu/a4g/ontology#OrderChangeConfirmation',
                                    'mention_id': 'C2.M1',
                                    'origin': 'EXPLICIT_MENTION',
                                    'supporting_fact_ids': [],
                                    'target_kind': 'CLASS'},
                          'gaps': None,
                          'immaterial_mentions': None,
                          'reason': None,
                          'status': 'GROUNDED'},
               'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                 'kind': 'Class',
                                                 'labels': ['Order Change Confirmation'],
                                                 'mentions': [{'mention_id': 'C2.M1', 'text': 'confirmation'}],
                                                 'qname': '<http://data.europa.eu/a4g/ontology#OrderChangeConfirmation>',
                                                 'ref': 'A1',
                                                 'uri': 'http://data.europa.eu/a4g/ontology#OrderChangeConfirmation'},
                                                {'entity_types': ['class'],
                                                 'kind': 'Class',
                                                 'labels': ['Buyer'],
                                                 'mentions': [{'mention_id': 'C2.M2', 'text': 'Buyer'}],
                                                 'qname': '<http://data.europa.eu/a4g/ontology#Buyer>',
                                                 'ref': 'A2',
                                                 'uri': 'http://data.europa.eu/a4g/ontology#Buyer'},
                                                {'entity_types': ['object_property'],
                                                 'kind': 'ObjectProperty',
                                                 'labels': ['specifies Buyer'],
                                                 'mentions': [{'mention_id': 'C2.M3', 'text': 'identifier URL'}],
                                                 'qname': '<http://data.europa.eu/a4g/ontology#specifiesBuyer>',
                                                 'ref': 'A3',
                                                 'uri': 'http://data.europa.eu/a4g/ontology#specifiesBuyer'}],
                           'configured_properties': [],
                           'constraint': {'constraint_id': 'C2',
                                          'logical_operator': None,
                                          'source_requirement': 'When defining an Order Change Confirmation, which '
                                                                'serves as a document providing information on the '
                                                                'acknowledgment of an order change, the record must '
                                                                'adhere to three strict relational requirements. '
                                                                'First, it must include exactly one direct link to '
                                                                'the specific Order Change it responds to, thereby '
                                                                'taking action in reaction to the formal request '
                                                                'specifying the requested change in goods, services, '
                                                                'or works to be delivered in respect to a previous '
                                                                'order. Additionally, the confirmation must specify '
                                                                'exactly one Buyer using a specific identifier URL, '
                                                                'indicating the agent responsible for awarding the '
                                                                'contract or purchasing the items. Finally, it must '
                                                                'provide exactly one direct link to the Seller, '
                                                                'identifying the agent who transfers the ownership '
                                                                'of the procurement results to the buyer.',
                                          'text': 'The confirmation must specify exactly one Buyer using a specific '
                                                  'identifier URL.'},
                           'domain_context': None,
                           'evidence': {'entities': [{'comments': ['A Role of an Agent that awards a Contract and/or '
                                                                   'purchases items. Additional information: In '
                                                                   'Public Procurement the Role of Buyer is carried '
                                                                   'out by the following types of Organisation: '
                                                                   'Contracting Authority, Contracting Entity, a '
                                                                   'defense Contractor, an international '
                                                                   'Organisation, or an organisation awarding a '
                                                                   'Contract subsidized by a Contracting Authority. '
                                                                   'In Pre-Award, the Buyer generally awards the '
                                                                   'Contract, however future purchasers may be '
                                                                   'foreseen. In Post-Award the buyer generally '
                                                                   'refers to the purchaser of items.'],
                                                      'iri': 'http://data.europa.eu/a4g/ontology#Buyer',
                                                      'kind': 'Class',
                                                      'labels': ['Buyer'],
                                                      'qname': '<http://data.europa.eu/a4g/ontology#Buyer>',
                                                      'ref': 'A2'},
                                                     {'comments': ['A Document providing information on the '
                                                                   'acknowledgment of the Order Change.'],
                                                      'iri': 'http://data.europa.eu/a4g/ontology#OrderChangeConfirmation',
                                                      'kind': 'Class',
                                                      'labels': ['Order Change Confirmation'],
                                                      'qname': '<http://data.europa.eu/a4g/ontology#OrderChangeConfirmation>',
                                                      'ref': 'A1'},
                                                     {'comments': ['Relation indicating that the instance of the '
                                                                   'concept involves the Buyer.'],
                                                      'iri': 'http://data.europa.eu/a4g/ontology#specifiesBuyer',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['specifies Buyer'],
                                                      'qname': '<http://data.europa.eu/a4g/ontology#specifiesBuyer>',
                                                      'ref': 'A3'},
                                                     {'comments': ['A Document providing information on the formal '
                                                                   'request from the Buyer to the Seller specifying '
                                                                   'the requested change in goods, services or works '
                                                                   'to be delivered in respect to a previous Order.'],
                                                      'iri': 'http://data.europa.eu/a4g/ontology#OrderChange',
                                                      'kind': 'Class',
                                                      'labels': ['Order Change'],
                                                      'qname': '<http://data.europa.eu/a4g/ontology#OrderChange>',
                                                      'ref': 'X1'},
                                                     {'comments': ['A Role of an Agent who transfers the ownership '
                                                                   'of the Procurement results (goods, services or '
                                                                   'works) to the Buyer. Additional information: A '
                                                                   'Role of an Agent that sells a Procurement Result '
                                                                   '(goods, services or work) to a Buyer. The Seller '
                                                                   'is bound by a Contract i.e. it has legal '
                                                                   'responsibility. The Seller may or may not be the '
                                                                   'same as the Supplier. The Seller may or may not '
                                                                   'issue the Invoice. The Seller may or may not be '
                                                                   'the owner of the credit owed by the Buyer.'],
                                                      'iri': 'http://data.europa.eu/a4g/ontology#Seller',
                                                      'kind': 'Class',
                                                      'labels': ['Seller'],
                                                      'qname': '<http://data.europa.eu/a4g/ontology#Seller>',
                                                      'ref': 'X2'},
                                                     {'comments': ['Takes action in reaction to an Order Change.'],
                                                      'iri': 'http://data.europa.eu/a4g/ontology#respondsToOrderChange',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['responds To Order Change'],
                                                      'qname': '<http://data.europa.eu/a4g/ontology#respondsToOrderChange>',
                                                      'ref': 'X3'},
                                                     {'comments': ['Relation indicating that the instance of the '
                                                                   'concept involves the Seller.'],
                                                      'iri': 'http://data.europa.eu/a4g/ontology#specifiesSeller',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['specifies Seller'],
                                                      'qname': '<http://data.europa.eu/a4g/ontology#specifiesSeller>',
                                                      'ref': 'X4'}],
                                        'facts': []},
                           'focus': {'kind': 'CLASS',
                                     'ref': 'A1',
                                     'uri': 'http://data.europa.eu/a4g/ontology#OrderChangeConfirmation'}},
               'replies': [{'feedback': None,
                            'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A3","inverse":false}],"min_count":1,"max_count":1},{"kind":"VALUE_TYPE","path":[{"property":"A3","inverse":false}],"class":"A2"}]}}',
                            'retry_kind': None}],
               'source': {'file': 'experiments/point12/expanded/runs/nl2-c02/cases/epo-35/trace/events.jsonl',
                          'model_io_lines': [47],
                          'step_id': 'S000050'}},
 'invoice-23/C1': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 4,
                   'logical_operator': 'IF_THEN',
                   'outcome': 'SEMANTIC_GAP',
                   'output': {'expression': None,
                              'focus': None,
                              'gaps': [{'alternatives': [],
                                        'constraint_id': 'C1',
                                        'detail': 'The constraint refers to a buyer role but no authorized ontology '
                                                  'term for that role is provided.',
                                        'gap_id': 'G:C1:MISSING_TERM:C1.M2',
                                        'kind': 'MISSING_TERM',
                                        'mention_id': 'C1.M2',
                                        'nominated': [],
                                        'parameter': None,
                                        'phrase': 'Buyer',
                                        'proposed_value': None,
                                        'role': 'class'}],
                              'immaterial_mentions': None,
                              'reason': None,
                              'status': 'SEMANTIC_GAP'},
                   'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': [],
                                                     'mentions': [{'mention_id': 'C1.M1', 'text': 'organization'},
                                                                  {'mention_id': 'C1.M4', 'text': 'buyer'}],
                                                     'qname': '<http://www.w3.org/ns/org#FormalOrganization>',
                                                     'ref': 'A1',
                                                     'uri': 'http://www.w3.org/ns/org#FormalOrganization'},
                                                    {'entity_types': ['datatype_property'],
                                                     'kind': 'DatatypeProperty',
                                                     'labels': ['hasCountryCode'],
                                                     'mentions': [{'mention_id': 'C1.M2', 'text': 'Buyer'},
                                                                  {'mention_id': 'C1.M3', 'text': 'country code'},
                                                                  {'mention_id': 'C1.M5', 'text': 'location'}],
                                                     'qname': '<http://purl.org/cerif/frapo/hasCountryCode>',
                                                     'ref': 'A2',
                                                     'uri': 'http://purl.org/cerif/frapo/hasCountryCode'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C1',
                                              'logical_operator': 'IF_THEN',
                                              'source_requirement': 'When defining a Formal Organization, specific '
                                                                    "data requirements apply based on the entity's "
                                                                    'role. If the organization is designated as a '
                                                                    'Buyer, it must include exactly one country code '
                                                                    "to properly indicate the buyer's location. This "
                                                                    'country code must be provided as a text string '
                                                                    'and cannot exceed three characters in length. '
                                                                    'If the organization does not hold the buyer '
                                                                    'role, this specific geographic constraint is '
                                                                    'waived. Enforcing this rule ensures that the '
                                                                    "required indication of the buyer's country is "
                                                                    'present, preventing compliance errors where '
                                                                    'data element 3207 is missing for the NAD+BY '
                                                                    'segment.',
                                              'text': 'If the organization is designated as a Buyer, it must include '
                                                      "exactly one country code to properly indicate the buyer's "
                                                      'location.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': ['Cotains the country code name of a party '
                                                                       'involved in the invoice'],
                                                          'iri': 'http://purl.org/cerif/frapo/hasCountryCode',
                                                          'kind': 'DatatypeProperty',
                                                          'labels': ['hasCountryCode'],
                                                          'qname': '<http://purl.org/cerif/frapo/hasCountryCode>',
                                                          'ref': 'A2'},
                                                         {'comments': [],
                                                          'iri': 'http://www.w3.org/ns/org#FormalOrganization',
                                                          'kind': 'Class',
                                                          'labels': [],
                                                          'qname': '<http://www.w3.org/ns/org#FormalOrganization>',
                                                          'ref': 'A1'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS',
                                         'ref': 'A1',
                                         'uri': 'http://www.w3.org/ns/org#FormalOrganization'},
                               'supplementary_values': [{'datatype': None,
                                                         'kind': 'AMBIGUOUS',
                                                         'ref': 'SV1',
                                                         'value': 'http://example.com/BuyerRole'}]},
                   'replies': [{'feedback': None,
                                'reply': '{\n'
                                         '  "status": "SEMANTIC_GAP",\n'
                                         '  "gaps": [\n'
                                         '    {\n'
                                         '      "kind": "MISSING_TERM",\n'
                                         '      "mention": "C1.M2",\n'
                                         '      "phrase": "Buyer",\n'
                                         '      "role": "class",\n'
                                         '      "nominated": [],\n'
                                         '      "detail": "The constraint refers to a buyer role but no authorized '
                                         'ontology term for that role is provided."\n'
                                         '    }\n'
                                         '  ]\n'
                                         '}',
                                'retry_kind': None}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c04/cases/invoice-23/trace/events.jsonl',
                              'model_io_lines': [37],
                              'step_id': 'S000056'}},
 'invoice-50/C1': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 1,
                   'logical_operator': 'IF_THEN',
                   'outcome': 'SEMANTIC_GAP',
                   'output': {'expression': None,
                              'focus': None,
                              'gaps': [{'alternatives': [],
                                        'constraint_id': 'C1',
                                        'detail': 'The constraint refers to an individual article, but no authorized '
                                                  'term for that individual is provided.',
                                        'gap_id': 'G:C1:MISSING_TERM:C1.M3',
                                        'kind': 'MISSING_TERM',
                                        'mention_id': 'C1.M3',
                                        'nominated': [],
                                        'parameter': None,
                                        'phrase': 'individual article',
                                        'proposed_value': None,
                                        'role': 'individual'}],
                              'immaterial_mentions': None,
                              'reason': None,
                              'status': 'SEMANTIC_GAP'},
                   'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': ['Item'],
                                                     'mentions': [{'mention_id': 'C1.M1', 'text': 'item record'}],
                                                     'qname': '<https://purl.org/edifact/ontology#Item>',
                                                     'ref': 'A1',
                                                     'uri': 'https://purl.org/edifact/ontology#Item'},
                                                    {'entity_types': ['datatype_property'],
                                                     'kind': 'DatatypeProperty',
                                                     'labels': ['hasNetPriceOfItem'],
                                                     'mentions': [{'mention_id': 'C1.M2', 'text': 'net price'}],
                                                     'qname': '<https://purl.org/edifact/ontology#hasNetPriceOfItem>',
                                                     'ref': 'A2',
                                                     'uri': 'https://purl.org/edifact/ontology#hasNetPriceOfItem'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C1',
                                              'logical_operator': 'IF_THEN',
                                              'source_requirement': 'When defining an item record, you must provide '
                                                                    'exactly one net price for the individual '
                                                                    'article. This mandatory value is required to '
                                                                    'fulfill the PRI+AAA segment, ensuring the '
                                                                    "item's net price is explicitly indicated. The "
                                                                    'price itself must be formatted as a decimal '
                                                                    'number and is strictly limited to a maximum '
                                                                    'length of thirteen characters.',
                                              'text': 'When defining an item record, you must provide exactly one '
                                                      'net price for the individual article.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': ['Contains all the information about a item'],
                                                          'iri': 'https://purl.org/edifact/ontology#Item',
                                                          'kind': 'Class',
                                                          'labels': ['Item'],
                                                          'qname': '<https://purl.org/edifact/ontology#Item>',
                                                          'ref': 'A1'},
                                                         {'comments': ['The price stated is the net price per item '
                                                                       'including allowances/ charges. '
                                                                       'Allowances/charges may be stated for '
                                                                       'information only.'],
                                                          'iri': 'https://purl.org/edifact/ontology#hasNetPriceOfItem',
                                                          'kind': 'DatatypeProperty',
                                                          'labels': ['hasNetPriceOfItem'],
                                                          'qname': '<https://purl.org/edifact/ontology#hasNetPriceOfItem>',
                                                          'ref': 'A2'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS',
                                         'ref': 'A1',
                                         'uri': 'https://purl.org/edifact/ontology#Item'},
                               'unresolved_mentions': [{'expected_kind': 'INDIVIDUAL',
                                                        'mention_id': 'C1.M3',
                                                        'text': 'individual article'}]},
                   'replies': [{'feedback': None,
                                'reply': '{\n'
                                         '  "status": "SEMANTIC_GAP",\n'
                                         '  "gaps": [\n'
                                         '    {\n'
                                         '      "kind": "MISSING_TERM",\n'
                                         '      "mention": "C1.M3",\n'
                                         '      "phrase": "individual article",\n'
                                         '      "role": "individual",\n'
                                         '      "nominated": [],\n'
                                         '      "detail": "The constraint refers to an individual article, but no '
                                         'authorized term for that individual is provided."\n'
                                         '    }\n'
                                         '  ]\n'
                                         '}',
                                'retry_kind': None}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c11/cases/invoice-50/trace/events.jsonl',
                              'model_io_lines': [13],
                              'step_id': 'S000013'}},
 'invoice-52/C1': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 2,
                   'logical_operator': 'IF_THEN',
                   'outcome': 'GROUNDED',
                   'output': {'expression': {'condition': {'kind': 'CARDINALITY',
                                                           'mention_ids': [],
                                                           'min_count': 0,
                                                           'path': {'steps': [{'inverse': False,
                                                                               'mention_id': 'C1.M2',
                                                                               'property_iri': 'https://purl.org/edifact/ontology#dateOrderNumberSupplier',
                                                                               'supporting_fact_ids': []}]},
                                                           'supporting_fact_ids': []},
                                             'consequence': {'kind': 'LOGICAL',
                                                             'mention_ids': [],
                                                             'operands': [{'kind': 'CARDINALITY',
                                                                           'max_count': 1,
                                                                           'mention_ids': [],
                                                                           'min_count': 1,
                                                                           'path': {'steps': [{'inverse': False,
                                                                                               'mention_id': 'C1.M2',
                                                                                               'property_iri': 'https://purl.org/edifact/ontology#dateOrderNumberSupplier',
                                                                                               'supporting_fact_ids': []}]},
                                                                           'supporting_fact_ids': []},
                                                                          {'datatype': 'STRING',
                                                                           'kind': 'VALUE_TYPE',
                                                                           'mention_ids': [],
                                                                           'path': {'steps': [{'inverse': False,
                                                                                               'mention_id': 'C1.M2',
                                                                                               'property_iri': 'https://purl.org/edifact/ontology#dateOrderNumberSupplier',
                                                                                               'supporting_fact_ids': []}]},
                                                                           'supporting_fact_ids': [],
                                                                           'value_kind': 'DATATYPE'}],
                                                             'operator': 'AND',
                                                             'supporting_fact_ids': []},
                                             'kind': 'IF_THEN',
                                             'mention_ids': [],
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://purl.org/edifact/ontology#Item',
                                        'mention_id': 'C1.M1',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'CLASS'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': None,
                              'status': 'GROUNDED'},
                   'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': ['Item'],
                                                     'mentions': [{'mention_id': 'C1.M1', 'text': 'item record'},
                                                                  {'mention_id': 'C1.M4', 'text': 'text string'}],
                                                     'qname': '<https://purl.org/edifact/ontology#Item>',
                                                     'ref': 'A1',
                                                     'uri': 'https://purl.org/edifact/ontology#Item'},
                                                    {'entity_types': ['datatype_property'],
                                                     'kind': 'DatatypeProperty',
                                                     'labels': ['dateOrderNumberSupplier'],
                                                     'mentions': [{'mention_id': 'C1.M2', 'text': 'date'},
                                                                  {'mention_id': 'C1.M3',
                                                                   'text': "supplier's order number"}],
                                                     'qname': '<https://purl.org/edifact/ontology#dateOrderNumberSupplier>',
                                                     'ref': 'A2',
                                                     'uri': 'https://purl.org/edifact/ontology#dateOrderNumberSupplier'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C1',
                                              'logical_operator': 'IF_THEN',
                                              'source_requirement': 'When defining an item record, you must provide '
                                                                    "exactly one date for the supplier's order "
                                                                    'number, which must be recorded as a text '
                                                                    'string. This strict requirement ensures that '
                                                                    "the date associated with the supplier's order "
                                                                    'reference, specifically identified as RFF+VN, '
                                                                    'is never missing from the item portion of the '
                                                                    'document.',
                                              'text': 'When defining an item record, you must provide exactly one '
                                                      "date for the supplier's order number, which must be recorded "
                                                      'as a text string.'},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': ['Contains all the information about a item'],
                                                          'iri': 'https://purl.org/edifact/ontology#Item',
                                                          'kind': 'Class',
                                                          'labels': ['Item'],
                                                          'qname': '<https://purl.org/edifact/ontology#Item>',
                                                          'ref': 'A1'},
                                                         {'comments': ['Date of the reference number assigned by '
                                                                       "supplier to a buyer's purchase order."],
                                                          'iri': 'https://purl.org/edifact/ontology#dateOrderNumberSupplier',
                                                          'kind': 'DatatypeProperty',
                                                          'labels': ['dateOrderNumberSupplier'],
                                                          'qname': '<https://purl.org/edifact/ontology#dateOrderNumberSupplier>',
                                                          'ref': 'A2'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS',
                                         'ref': 'A1',
                                         'uri': 'https://purl.org/edifact/ontology#Item'}},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"GROUNDED","expression":{"kind":"IF_THEN","condition":{"kind":"CARDINALITY","path":[],"min_count":0,"max_count":null},"consequence":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":1},{"kind":"VALUE_TYPE","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"datatype":"STRING"}]}}}',
                                'retry_kind': None},
                               {'feedback': 'Your previous reply could not be used: expression.condition: a path is '
                                            'a non-empty list of steps\n'
                                            'Reply again with ONLY the JSON object described above, without markdown '
                                            'fences or commentary.',
                                'reply': '{"status":"GROUNDED","expression":{"kind":"IF_THEN","condition":{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":0,"max_count":null},"consequence":{"kind":"LOGICAL","operator":"AND","operands":[{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":1},{"kind":"VALUE_TYPE","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"datatype":"STRING"}]}}}',
                                'retry_kind': 'repair'}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c10/cases/invoice-52/trace/events.jsonl',
                              'model_io_lines': [21, 22],
                              'step_id': 'S000022'}},
 'invoice-53/C1': {'error': None,
                   'final_context_attempt': False,
                   'first_outcome': 'SEMANTIC_GAP',
                   'ground_steps': 2,
                   'logical_operator': 'OR',
                   'outcome': 'GROUNDED',
                   'output': {'expression': {'kind': 'LOGICAL',
                                             'mention_ids': [],
                                             'operands': [{'kind': 'CARDINALITY',
                                                           'mention_ids': [],
                                                           'min_count': 1,
                                                           'path': {'steps': [{'inverse': False,
                                                                               'mention_id': 'C1.M2',
                                                                               'property_iri': 'https://purl.org/edifact/ontology#hasProductIdentification',
                                                                               'supporting_fact_ids': []}]},
                                                           'supporting_fact_ids': []},
                                                          {'kind': 'CARDINALITY',
                                                           'mention_ids': [],
                                                           'min_count': 1,
                                                           'path': {'steps': [{'inverse': False,
                                                                               'mention_id': 'C1.M3',
                                                                               'property_iri': 'https://purl.org/edifact/ontology#itemNumberSupplier',
                                                                               'supporting_fact_ids': []}]},
                                                           'supporting_fact_ids': []}],
                                             'operator': 'OR',
                                             'supporting_fact_ids': []},
                              'focus': {'entity_iri': 'https://purl.org/edifact/ontology#Item',
                                        'mention_id': 'C1.M1',
                                        'origin': 'EXPLICIT_MENTION',
                                        'supporting_fact_ids': [],
                                        'target_kind': 'CLASS'},
                              'gaps': None,
                              'immaterial_mentions': None,
                              'reason': None,
                              'status': 'GROUNDED'},
                   'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                     'kind': 'Class',
                                                     'labels': ['Item'],
                                                     'mentions': [{'mention_id': 'C1.M1', 'text': 'Item'}],
                                                     'qname': '<https://purl.org/edifact/ontology#Item>',
                                                     'ref': 'A1',
                                                     'uri': 'https://purl.org/edifact/ontology#Item'},
                                                    {'entity_types': ['datatype_property'],
                                                     'kind': 'DatatypeProperty',
                                                     'labels': ['hasProductIdentification'],
                                                     'mentions': [{'mention_id': 'C1.M2',
                                                                   'text': 'LIN segment for the EAN article number'}],
                                                     'qname': '<https://purl.org/edifact/ontology#hasProductIdentification>',
                                                     'ref': 'A2',
                                                     'uri': 'https://purl.org/edifact/ontology#hasProductIdentification'},
                                                    {'entity_types': ['datatype_property'],
                                                     'kind': 'DatatypeProperty',
                                                     'labels': ['itemNumberSupplier'],
                                                     'mentions': [{'mention_id': 'C1.M3',
                                                                   'text': "PIA segment for the supplier's article "
                                                                           'number'}],
                                                     'qname': '<https://purl.org/edifact/ontology#itemNumberSupplier>',
                                                     'ref': 'A3',
                                                     'uri': 'https://purl.org/edifact/ontology#itemNumberSupplier'}],
                               'configured_properties': [],
                               'constraint': {'constraint_id': 'C1',
                                              'logical_operator': 'OR',
                                              'source_requirement': 'When defining an Item record, strict '
                                                                    'identification rules apply to ensure that '
                                                                    'critical system segments are not missing, '
                                                                    'specifically the LIN segment for the EAN '
                                                                    'article number or the PIA segment for the '
                                                                    "supplier's article number. To satisfy this "
                                                                    'validation rule, the item must provide at least '
                                                                    'one of two acceptable text-based identifiers. '
                                                                    'It must either include a product identification '
                                                                    'explicitly set to the exact value of '
                                                                    'International Article Number, or alternatively, '
                                                                    'it must specify a supplier item number. Failing '
                                                                    'to provide at least one of these two '
                                                                    'identification methods will result in an '
                                                                    'invalid item record.',
                                              'text': 'When defining an Item record, it must include the LIN segment '
                                                      'for the EAN article number or the PIA segment for the '
                                                      "supplier's article number."},
                               'domain_context': None,
                               'evidence': {'entities': [{'comments': ['Contains all the information about a item'],
                                                          'iri': 'https://purl.org/edifact/ontology#Item',
                                                          'kind': 'Class',
                                                          'labels': ['Item'],
                                                          'qname': '<https://purl.org/edifact/ontology#Item>',
                                                          'ref': 'A1'},
                                                         {'comments': ['Identification of the product'],
                                                          'iri': 'https://purl.org/edifact/ontology#hasProductIdentification',
                                                          'kind': 'DatatypeProperty',
                                                          'labels': ['hasProductIdentification'],
                                                          'qname': '<https://purl.org/edifact/ontology#hasProductIdentification>',
                                                          'ref': 'A2'},
                                                         {'comments': ['Number assigned to an article by the '
                                                                       'supplier of that article.'],
                                                          'iri': 'https://purl.org/edifact/ontology#itemNumberSupplier',
                                                          'kind': 'DatatypeProperty',
                                                          'labels': ['itemNumberSupplier'],
                                                          'qname': '<https://purl.org/edifact/ontology#itemNumberSupplier>',
                                                          'ref': 'A3'}],
                                            'facts': []},
                               'focus': {'kind': 'CLASS',
                                         'ref': 'A1',
                                         'uri': 'https://purl.org/edifact/ontology#Item'}},
                   'replies': [{'feedback': None,
                                'reply': '{"status":"GROUNDED","expression":{"kind":"LOGICAL","operator":"OR","operands":[{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":null},{"kind":"CARDINALITY","path":[{"property":"A3","inverse":false,"fact_ids":[]}],"min_count":1,"max_count":null}]}}',
                                'retry_kind': None}],
                   'source': {'file': 'experiments/point12/expanded/runs/nl2-c07/cases/invoice-53/trace/events.jsonl',
                              'model_io_lines': [28],
                              'step_id': 'S000039'}},
 'invoice-6/C3': {'error': None,
                  'final_context_attempt': False,
                  'first_outcome': 'SEMANTIC_GAP',
                  'ground_steps': 2,
                  'logical_operator': None,
                  'outcome': 'GROUNDED',
                  'output': {'expression': {'kind': 'STRING_FORM',
                                            'max_length': 35,
                                            'mention_ids': [],
                                            'path': {'steps': [{'inverse': False,
                                                                'mention_id': 'C3.M1',
                                                                'property_iri': 'https://purl.org/edifact/ontology#orderNumberSupplier',
                                                                'supporting_fact_ids': []}]},
                                            'supporting_fact_ids': []},
                             'focus': {'entity_iri': 'https://purl.org/edifact/ontology#orderNumberSupplier',
                                       'mention_id': 'C3.M1',
                                       'origin': 'EXPLICIT_MENTION',
                                       'supporting_fact_ids': [],
                                       'target_kind': 'SUBJECTS_OF'},
                             'gaps': None,
                             'immaterial_mentions': None,
                             'reason': None,
                             'status': 'GROUNDED'},
                  'payload': {'authorized_terms': [{'entity_types': ['datatype_property'],
                                                    'kind': 'DatatypeProperty',
                                                    'labels': ['orderNumberSupplier'],
                                                    'mentions': [{'mention_id': 'C3.M1', 'text': 'RFF+VN reference'}],
                                                    'qname': '<https://purl.org/edifact/ontology#orderNumberSupplier>',
                                                    'ref': 'A1',
                                                    'uri': 'https://purl.org/edifact/ontology#orderNumberSupplier'}],
                              'configured_properties': [],
                              'constraint': {'constraint_id': 'C3',
                                             'logical_operator': None,
                                             'source_requirement': 'For any details of an Invoice record, the '
                                                                   "supplier's order number located in the header "
                                                                   'must be recorded as a standard text string. To '
                                                                   'ensure proper data formatting and prevent the '
                                                                   'entry from being too long, this specific '
                                                                   'reference, commonly known as RFF+VN, is strictly '
                                                                   'limited to a maximum length of 35 characters.',
                                             'text': 'The RFF+VN reference must be strictly limited to a maximum '
                                                     'length of 35 characters.'},
                              'domain_context': None,
                              'evidence': {'entities': [{'comments': ['Reference number assigned by supplier to a '
                                                                      "buyer's purchase order."],
                                                         'iri': 'https://purl.org/edifact/ontology#orderNumberSupplier',
                                                         'kind': 'DatatypeProperty',
                                                         'labels': ['orderNumberSupplier'],
                                                         'qname': '<https://purl.org/edifact/ontology#orderNumberSupplier>',
                                                         'ref': 'A1'},
                                                        {'comments': ['Contains all the general information about an '
                                                                      'invoice'],
                                                         'iri': 'https://purl.org/edifact/ontology#InvoiceDetails',
                                                         'kind': 'Class',
                                                         'labels': ['InvoiceDetails'],
                                                         'qname': '<https://purl.org/edifact/ontology#InvoiceDetails>',
                                                         'ref': 'X1'}],
                                           'facts': []},
                              'focus': {'kind': 'SUBJECTS_OF',
                                        'ref': 'A1',
                                        'uri': 'https://purl.org/edifact/ontology#orderNumberSupplier'}},
                  'replies': [{'feedback': None,
                               'reply': '{"status":"GROUNDED","expression":{"kind":"STRING_FORM","path":[],"pattern":null,"min_length":null,"max_length":35}}',
                               'retry_kind': None},
                              {'feedback': 'Your previous reply could not be used: expression: a path is a non-empty '
                                           'list of steps\n'
                                           'Reply again with ONLY the JSON object described above, without markdown '
                                           'fences or commentary.',
                               'reply': '{"status":"GROUNDED","expression":{"kind":"STRING_FORM","path":[{"property":"A1","inverse":false,"fact_ids":[]}],"pattern":null,"min_length":null,"max_length":35}}',
                               'retry_kind': 'repair'}],
                  'source': {'file': 'experiments/point12/expanded/runs/nl2-c06/cases/invoice-6/trace/events.jsonl',
                             'model_io_lines': [19, 20],
                             'step_id': 'S000024'}},
 'snik-4/C1': {'error': None,
               'final_context_attempt': False,
               'first_outcome': 'SEMANTIC_GAP',
               'ground_steps': 2,
               'logical_operator': None,
               'outcome': 'DIRECT_SYNTHESIS_REQUIRED',
               'output': {'expression': {'condition_text': 'An instance of EntityType (A1) or Function (A2) must not '
                                                           'have an outgoing A3 (rdf:value) link to an instance of '
                                                           'Role (A4).',
                                         'kind': 'COMPLEX_CONDITION',
                                         'mention_ids': ['C1.M2', 'C1.M3', 'C1.M4'],
                                         'mentioned_entities': ['http://www.snik.eu/ontology/meta/Function',
                                                                'http://www.snik.eu/ontology/meta/Role'],
                                         'mentioned_properties': ['http://www.w3.org/1999/02/22-rdf-syntax-ns#value'],
                                         'supporting_fact_ids': []},
                          'focus': {'entity_iri': 'http://www.snik.eu/ontology/meta/EntityType',
                                    'mention_id': 'C1.M1',
                                    'origin': 'EXPLICIT_MENTION',
                                    'supporting_fact_ids': [],
                                    'target_kind': 'CLASS'},
                          'gaps': None,
                          'immaterial_mentions': None,
                          'reason': {'detail': 'The constraint refers to a prohibition on linking EntityType or '
                                               'Function to a Role via the “categorized as” property, but the '
                                               'property’s domain/range are not known, so the condition cannot be '
                                               'expressed with the available terms.',
                                     'reason_code': 'unsupported_semantics'},
                          'status': 'DIRECT_SYNTHESIS_REQUIRED'},
               'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                 'kind': 'Class',
                                                 'labels': ['entity type'],
                                                 'mentions': [{'mention_id': 'C1.M1', 'text': 'entity type'}],
                                                 'qname': '<http://www.snik.eu/ontology/meta/EntityType>',
                                                 'ref': 'A1',
                                                 'uri': 'http://www.snik.eu/ontology/meta/EntityType'},
                                                {'entity_types': ['class'],
                                                 'kind': 'Class',
                                                 'labels': ['Function'],
                                                 'mentions': [{'mention_id': 'C1.M2', 'text': 'function'}],
                                                 'qname': '<http://www.snik.eu/ontology/meta/Function>',
                                                 'ref': 'A2',
                                                 'uri': 'http://www.snik.eu/ontology/meta/Function'},
                                                {'entity_types': ['rdf_property'],
                                                 'kind': 'Unknown',
                                                 'labels': [],
                                                 'mentions': [{'mention_id': 'C1.M4', 'text': 'categorized as'}],
                                                 'qname': '<http://www.w3.org/1999/02/22-rdf-syntax-ns#value>',
                                                 'ref': 'A3',
                                                 'uri': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#value'},
                                                {'entity_types': ['class'],
                                                 'kind': 'Class',
                                                 'labels': ['role'],
                                                 'mentions': [{'mention_id': 'C1.M3', 'text': 'role'}],
                                                 'qname': '<http://www.snik.eu/ontology/meta/Role>',
                                                 'ref': 'A4',
                                                 'uri': 'http://www.snik.eu/ontology/meta/Role'}],
                           'configured_properties': [],
                           'constraint': {'constraint_id': 'C1',
                                          'logical_operator': None,
                                          'source_requirement': 'An entity type or a function cannot be categorized '
                                                                'as a specific type of role.',
                                          'text': 'An entity type or a function cannot be categorized as a specific '
                                                  'type of role.'},
                           'domain_context': None,
                           'evidence': {'entities': [{'comments': ['An entity type is any kind of information that '
                                                                   'is consumed, produced or modified by a task. '
                                                                   'These can be documents, data structures, '
                                                                   'objects, roles, specified by data types or even '
                                                                   'paper based artifacts.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/EntityType',
                                                      'kind': 'Class',
                                                      'labels': ['entity type'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/EntityType>',
                                                      'ref': 'A1'},
                                                     {'comments': ['Functions describe what is to be done in IM '
                                                                   'departments. They update or use information '
                                                                   'which is represented by entity.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/Function',
                                                      'kind': 'Class',
                                                      'labels': ['Function'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/Function>',
                                                      'ref': 'A2'},
                                                     {'comments': ['Rollen beschreiben Personen und Personengruppen, '
                                                                   'die im Rahmen des Informationsmanagements im '
                                                                   'Krankenhaus und der Patientenbehandlung '
                                                                   'anzutreffen sind.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/Role',
                                                      'kind': 'Class',
                                                      'labels': ['role'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/Role>',
                                                      'ref': 'A4'},
                                                     {'comments': [],
                                                      'iri': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#value',
                                                      'kind': 'Unknown',
                                                      'labels': [],
                                                      'qname': '<http://www.w3.org/1999/02/22-rdf-syntax-ns#value>',
                                                      'ref': 'A3'},
                                                     {'comments': ['The subject is a subclass of a class.'],
                                                      'iri': 'http://www.w3.org/2000/01/rdf-schema#subClassOf',
                                                      'kind': 'Property',
                                                      'labels': ['subClassOf'],
                                                      'qname': '<http://www.w3.org/2000/01/rdf-schema#subClassOf>',
                                                      'ref': 'X1'}],
                                        'facts': []},
                           'focus': {'kind': 'CLASS',
                                     'ref': 'A1',
                                     'uri': 'http://www.snik.eu/ontology/meta/EntityType'}},
               'replies': [{'feedback': None,
                            'reply': '{"status":"CONTEXT_REQUEST","request_type":"get_property_structure","purpose":"need '
                                     "domain and range of the 'categorized as' property to determine if it links "
                                     'EntityType or Function to '
                                     'Role","parameters":{"property_uris":["A3"],"include":["domain","range"]}}',
                            'retry_kind': None},
                           {'feedback': None,
                            'reply': '{"status":"DIRECT_SYNTHESIS_REQUIRED","reason_code":"unsupported_semantics","detail":"The '
                                     'constraint refers to a prohibition on linking EntityType or Function to a Role '
                                     'via the “categorized as” property, but the property’s domain/range are not '
                                     'known, so the condition cannot be expressed with the available '
                                     'terms.","expression":{"kind":"COMPLEX_CONDITION","condition":"An instance of '
                                     'EntityType (A1) or Function (A2) must not have an outgoing A3 (rdf:value) link '
                                     'to an instance of Role '
                                     '(A4).","mentioned_properties":["A3"],"mentioned_entities":["A1","A2","A4"],"values":[]}}',
                            'retry_kind': 'context_response'}],
               'source': {'file': 'experiments/point12/expanded/runs/nl2-c06/cases/snik-4/trace/events.jsonl',
                          'model_io_lines': [10, 11],
                          'step_id': 'S000014'}},
 'snik-7/C9': {'error': None,
               'final_context_attempt': False,
               'first_outcome': 'RETRIEVE_MORE_CONTEXT',
               'ground_steps': 5,
               'logical_operator': None,
               'outcome': 'GROUNDED',
               'output': {'expression': {'kind': 'CARDINALITY',
                                         'max_count': 0,
                                         'mention_ids': [],
                                         'min_count': 0,
                                         'path': {'steps': [{'inverse': False,
                                                             'mention_id': 'C9.M2',
                                                             'property_iri': 'http://www.snik.eu/ontology/meta/softwareProduct',
                                                             'supporting_fact_ids': []}]},
                                         'supporting_fact_ids': []},
                          'focus': {'entity_iri': 'http://www.snik.eu/ontology/meta/EntityType',
                                    'mention_id': 'C9.M1',
                                    'origin': 'EXPLICIT_MENTION',
                                    'supporting_fact_ids': [],
                                    'target_kind': 'CLASS'},
                          'gaps': None,
                          'immaterial_mentions': None,
                          'reason': None,
                          'status': 'GROUNDED'},
               'payload': {'authorized_terms': [{'entity_types': ['class'],
                                                 'kind': 'Class',
                                                 'labels': ['entity type'],
                                                 'mentions': [{'mention_id': 'C9.M1', 'text': 'entity type'}],
                                                 'qname': '<http://www.snik.eu/ontology/meta/EntityType>',
                                                 'ref': 'A1',
                                                 'uri': 'http://www.snik.eu/ontology/meta/EntityType'},
                                                {'entity_types': ['object_property'],
                                                 'kind': 'ObjectProperty',
                                                 'labels': ['software product'],
                                                 'mentions': [{'mention_id': 'C9.M2', 'text': 'software products'}],
                                                 'qname': '<http://www.snik.eu/ontology/meta/softwareProduct>',
                                                 'ref': 'A2',
                                                 'uri': 'http://www.snik.eu/ontology/meta/softwareProduct'}],
                           'configured_properties': [],
                           'constraint': {'constraint_id': 'C9',
                                          'logical_operator': None,
                                          'source_requirement': 'Every top class must be categorized as exactly one '
                                                                'of three things: an entity type, a function, or a '
                                                                'role. Any top class can be linked to other concepts '
                                                                'through exact, close, related, broader, or narrower '
                                                                'matches, and can be marked as a homonym. Beyond '
                                                                'these matching links, each category is strictly '
                                                                'limited in what characteristics it can have. An '
                                                                'entity type may only include a label, entity type '
                                                                'components, and information about what it is based '
                                                                'on, while specifically ignoring traits like '
                                                                'software products, typical features, supported '
                                                                'functions, or communication with other components. '
                                                                'A function is restricted to having a label, '
                                                                'function components, and relationships showing that '
                                                                'it uses, updates, increases, or decreases an entity '
                                                                'type. Similarly, a role is limited to having a '
                                                                'label, role components, and details about its '
                                                                'duties, such as being involved in a task, being '
                                                                'responsible for another role, function, or entity '
                                                                'type, or having the authority to approve functions '
                                                                'and entity types.',
                                          'text': 'An entity type must not include software products.'},
                           'domain_context': None,
                           'evidence': {'entities': [{'comments': ['An entity type is any kind of information that '
                                                                   'is consumed, produced or modified by a task. '
                                                                   'These can be documents, data structures, '
                                                                   'objects, roles, specified by data types or even '
                                                                   'paper based artifacts.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/EntityType',
                                                      'kind': 'Class',
                                                      'labels': ['entity type'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/EntityType>',
                                                      'ref': 'A1'},
                                                     {'comments': ['The software product under which a computer '
                                                                   'based application component is distributed.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/softwareProduct',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['software product'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/softwareProduct>',
                                                      'ref': 'A2'},
                                                     {'comments': ['Functions describe what is to be done in IM '
                                                                   'departments. They update or use information '
                                                                   'which is represented by entity.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/Function',
                                                      'kind': 'Class',
                                                      'labels': ['Function'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/Function>',
                                                      'ref': 'X1'},
                                                     {'comments': ['Rollen beschreiben Personen und Personengruppen, '
                                                                   'die im Rahmen des Informationsmanagements im '
                                                                   'Krankenhaus und der Patientenbehandlung '
                                                                   'anzutreffen sind.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/Role',
                                                      'kind': 'Class',
                                                      'labels': ['role'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/Role>',
                                                      'ref': 'X2'},
                                                     {'comments': ['Superclass of entity type, role and function.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/Top',
                                                      'kind': 'Class',
                                                      'labels': ['top class'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/Top>',
                                                      'ref': 'X3'},
                                                     {'comments': ['The role approves the entity type or can '
                                                                   'potentially approve it.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/approvesEntityType',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['approves'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/approvesEntityType>',
                                                      'ref': 'X4'},
                                                     {'comments': ['The role approves the Function or can '
                                                                   'potentially approve it.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/approvesFunction',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['approves'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/approvesFunction>',
                                                      'ref': 'X5'},
                                                     {'comments': ['The subject is an application component that '
                                                                   'communicates with another application '
                                                                   'component.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/communicatesWith',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['communicates with'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/communicatesWith>',
                                                      'ref': 'X6'},
                                                     {'comments': ['The subject is a function that decreases a '
                                                                   'measurable entity type.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/decreases',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['decreases'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/decreases>',
                                                      'ref': 'X7'},
                                                     {'comments': ['The subject is an entity type that has another '
                                                                   'entity type as component (part).'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/entityTypeComponent',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['entity type component'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/entityTypeComponent>',
                                                      'ref': 'X8'},
                                                     {'comments': ['The subject is a function that has another '
                                                                   'function as component (part).'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/functionComponent',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['function component'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/functionComponent>',
                                                      'ref': 'X9'},
                                                     {'comments': ['Sounds similar but has a different meaning.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/homonym',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['homonym'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/homonym>',
                                                      'ref': 'X10'},
                                                     {'comments': ['The subject is a function that increases a '
                                                                   'measurable entity type.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/increases',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['increases'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/increases>',
                                                      'ref': 'X11'},
                                                     {'comments': ['Der Objekttyp wird von einem anderen Objekttyp '
                                                                   'erzeugt.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/isBasedOn',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['is based on'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/isBasedOn>',
                                                      'ref': 'X12'},
                                                     {'comments': ['Die Rolle ist in der Aufgabe involviert, z.B. '
                                                                   'durch Teilnahme oder operative Mitarbeit'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/isInvolvedIn',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['is involved in'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/isInvolvedIn>',
                                                      'ref': 'X13'},
                                                     {'comments': ['is responsible for an entity type'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/isResponsibleForEntityType',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['is responsible for '],
                                                      'qname': '<http://www.snik.eu/ontology/meta/isResponsibleForEntityType>',
                                                      'ref': 'X14'},
                                                     {'comments': ['is responsible for a function'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/isResponsibleForFunction',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['is responsible for '],
                                                      'qname': '<http://www.snik.eu/ontology/meta/isResponsibleForFunction>',
                                                      'ref': 'X15'},
                                                     {'comments': ['is responsible for a role'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/isResponsibleForRole',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['is responsible for '],
                                                      'qname': '<http://www.snik.eu/ontology/meta/isResponsibleForRole>',
                                                      'ref': 'X16'},
                                                     {'comments': ['The subject is a role that has another role as '
                                                                   'component (part).'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/roleComponent',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['role component'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/roleComponent>',
                                                      'ref': 'X17'},
                                                     {'comments': ['A function that an application component '
                                                                   'supports.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/supports',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['supports'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/supports>',
                                                      'ref': 'X18'},
                                                     {'comments': [],
                                                      'iri': 'http://www.snik.eu/ontology/meta/typicalFeature',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['typical feature'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/typicalFeature>',
                                                      'ref': 'X19'},
                                                     {'comments': ['The subject is a function that updates an entity '
                                                                   'type.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/updates',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['updates'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/updates>',
                                                      'ref': 'X20'},
                                                     {'comments': ['The function requires data about the entity '
                                                                   'type.'],
                                                      'iri': 'http://www.snik.eu/ontology/meta/uses',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['uses'],
                                                      'qname': '<http://www.snik.eu/ontology/meta/uses>',
                                                      'ref': 'X21'},
                                                     {'comments': ['skos:broadMatch is used to state a hierarchical '
                                                                   'mapping link between two conceptual resources in '
                                                                   'different concept schemes.'],
                                                      'iri': 'http://www.w3.org/2004/02/skos/core#broadMatch',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['has broader match'],
                                                      'qname': '<http://www.w3.org/2004/02/skos/core#broadMatch>',
                                                      'ref': 'X22'},
                                                     {'comments': ['skos:closeMatch is used to link two concepts '
                                                                   'that are sufficiently similar that they can be '
                                                                   'used interchangeably in some information '
                                                                   'retrieval applications. In order to avoid the '
                                                                   'possibility of "compound errors" when combining '
                                                                   'mappings across more than two concept schemes, '
                                                                   'skos:closeMatch is not declared to be a '
                                                                   'transitive property.'],
                                                      'iri': 'http://www.w3.org/2004/02/skos/core#closeMatch',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['has close match'],
                                                      'qname': '<http://www.w3.org/2004/02/skos/core#closeMatch>',
                                                      'ref': 'X23'},
                                                     {'comments': ['skos:exactMatch is disjoint with each of the '
                                                                   'properties skos:broadMatch and '
                                                                   'skos:relatedMatch.'],
                                                      'iri': 'http://www.w3.org/2004/02/skos/core#exactMatch',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['has exact match'],
                                                      'qname': '<http://www.w3.org/2004/02/skos/core#exactMatch>',
                                                      'ref': 'X24'},
                                                     {'comments': ['skos:narrowMatch is used to state a hierarchical '
                                                                   'mapping link between two conceptual resources in '
                                                                   'different concept schemes.'],
                                                      'iri': 'http://www.w3.org/2004/02/skos/core#narrowMatch',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['has narrower match'],
                                                      'qname': '<http://www.w3.org/2004/02/skos/core#narrowMatch>',
                                                      'ref': 'X25'},
                                                     {'comments': ['skos:relatedMatch is used to state an '
                                                                   'associative mapping link between two conceptual '
                                                                   'resources in different concept schemes.'],
                                                      'iri': 'http://www.w3.org/2004/02/skos/core#relatedMatch',
                                                      'kind': 'ObjectProperty',
                                                      'labels': ['has related match'],
                                                      'qname': '<http://www.w3.org/2004/02/skos/core#relatedMatch>',
                                                      'ref': 'X26'}],
                                        'facts': []},
                           'focus': {'kind': 'CLASS',
                                     'ref': 'A1',
                                     'uri': 'http://www.snik.eu/ontology/meta/EntityType'}},
               'replies': [{'feedback': None,
                            'reply': '{"status":"GROUNDED","expression":{"kind":"CARDINALITY","path":[{"property":"A2","inverse":false,"fact_ids":[]}],"min_count":0,"max_count":0}}',
                            'retry_kind': None}],
               'source': {'file': 'experiments/point12/expanded/runs/nl2-c02/cases/snik-7/trace/events.jsonl',
                          'model_io_lines': [125],
                          'step_id': 'S000141'}}}
