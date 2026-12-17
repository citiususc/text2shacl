"""Persisted Decomposer replies (NL2SHACL, real model) whose constraints do or do not depend on the
requirement's opening frame for what they are about: read once from
``the recorded regression fixture*/cases/<id>/trace/model_io.jsonl`` (every Decomposer reply, in call order, with
the provider's finish_reason), ``request.json`` (the requirement) and ``trace/events.jsonl`` (the constraint texts the
run kept), and kept here verbatim, so that ``tests/test_inherited_scope.py`` replays them without the experiment
directory and without a model. ``no_initial_target``: the constraints the run's first target selection left without a
target (``the recorded regression fixture``).

chemrof-15  "When curating a chemical mixture,..."; eleven of thirteen constraints never name the mixture ("It may
            include...", "The mixture can...", "The record allows...", "The InChI chemical sublayer must...").
invoice-50  "When defining an item record,..."; "The price itself must be formatted as a decimal number."
invoice-44  "When defining a Formal Organization,..."; "This Global Location Number must be..."; C3 depends on C1
            ("this strict location number constraint is waived"): a dependency between constraints, not a frame.
invoice-38  "When defining a Formal Organization,..."; two conditional constraints, the second one referring to the
            first ("exempt from this condition"); one uncovered sentence classified by a second call.
snik-1      no opening frame; "No arbitrary information can be added." names nothing it is about.
snik-7      no opening frame; every constraint names its own subject (a control); one uncovered sentence classified by
            a second call.
"""

INHERITED_SCOPE_CASES = {'chemrof-15': {'constraints': ['Every chemical mixture must specify exactly one string-based identifier.',
                                'It may include at most one standard string-based name, such as nickel or carbon-16.',
                                'It may include at most one string representing its IUPAC name.',
                                'The mixture can be categorized under at most one general type.',
                                'The mixture may define at most one hierarchical relationship to an ontology class, '
                                'formatted as an internal nested record, to indicate whether it is a subtype of a '
                                'broader grouping or classified by a specific element.',
                                'It can specify at most one chemical role, which must also be structured as an '
                                'internal nested record.',
                                'The record allows for at most one empirical formula where numbers denote the relative '
                                'proportion of atoms, such as CH2O for glucose.',
                                'The mixture can have at most one overall InChI string.',
                                'The mixture may have at most one InChI chemical sublayer representing the main '
                                'chemical formula.',
                                'The InChI chemical sublayer must strictly consist of uppercase letters, numbers, and '
                                'periods.',
                                'It may feature at most one InChI atom connections sublayer to describe how '
                                'non-hydrogen atoms are bonded in sequence.',
                                'The InChI atom connections sublayer must always begin with the lowercase letter c.',
                                'A single boolean value can be provided to indicate whether the chemical mixture is a '
                                'radical.'],
                'no_initial_target': ['C2', 'C3', 'C6', 'C7', 'C10', 'C11', 'C12'],
                'replies': [('{\n'
                             '  "constraints": [\n'
                             '    {\n'
                             '      "text": "Every chemical mixture must specify exactly one string-based '
                             'identifier.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "It may include at most one standard string-based name, such as nickel or '
                             'carbon-16.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "It may include at most one string representing its IUPAC name.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The mixture can be categorized under at most one general type.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The mixture may define at most one hierarchical relationship to an '
                             'ontology class, formatted as an internal nested record, to indicate whether it is a '
                             'subtype of a broader grouping or classified by a specific element.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "It can specify at most one chemical role, which must also be structured '
                             'as an internal nested record.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The record allows for at most one empirical formula where numbers denote '
                             'the relative proportion of atoms, such as CH2O for glucose.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The mixture can have at most one overall InChI string.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The mixture may have at most one InChI chemical sublayer representing the '
                             'main chemical formula.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The InChI chemical sublayer must strictly consist of uppercase letters, '
                             'numbers, and periods.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "It may feature at most one InChI atom connections sublayer to describe '
                             'how non-hydrogen atoms are bonded in sequence.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The InChI atom connections sublayer must always begin with the lowercase '
                             'letter c.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "A single boolean value can be provided to indicate whether the chemical '
                             'mixture is a radical.",\n'
                             '      "logical_operator": null\n'
                             '    }\n'
                             '  ],\n'
                             '  "excluded_statements": [\n'
                             '    {\n'
                             '      "text": "When curating a chemical mixture, defined as a polyatomic entity '
                             'consisting of two or more weakly bound parts with known or unknown stoichiometry, the '
                             'data model enforces specific rules while remaining open to additional properties.",\n'
                             '      "reason": "NO_CONSTRAINT"\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "It may include SMILES strings, which provide an encoding of the molecular '
                             'graph without chiral or isotopic information.",\n'
                             '      "reason": "NOT_VALIDATION"\n'
                             '    }\n'
                             '  ]\n'
                             '}',
                             'stop')],
                'requirement': 'When curating a chemical mixture, defined as a polyatomic entity consisting of two or '
                               'more weakly bound parts with known or unknown stoichiometry, the data model enforces '
                               'specific rules while remaining open to additional properties. Every chemical mixture '
                               'must specify exactly one string-based identifier. It may include at most one standard '
                               'string-based name, such as nickel or carbon-16, as well as a single string '
                               'representing its IUPAC name. The mixture can be categorized under at most one general '
                               'type and may define a single hierarchical relationship to an ontology class, formatted '
                               'as an internal nested record, to indicate whether it is a subtype of a broader '
                               'grouping or classified by a specific element. Additionally, it can specify at most one '
                               'chemical role, which must also be structured as an internal nested record. To describe '
                               'its composition, the record allows for a single empirical formula where numbers denote '
                               'the relative proportion of atoms, such as CH2O for glucose. It may include SMILES '
                               'strings, which provide an encoding of the molecular graph without chiral or isotopic '
                               'information. For standardized representation, the mixture can have at most one overall '
                               'InChI string. This can be further detailed by a single InChI chemical sublayer '
                               'representing the main chemical formula, which must strictly consist of uppercase '
                               'letters, numbers, and periods. It may also feature at most one InChI atom connections '
                               'sublayer to describe how non-hydrogen atoms are bonded in sequence, which must always '
                               'begin with the lowercase letter c. Finally, a single boolean value can be provided to '
                               'indicate whether the chemical mixture is a radical.'},
 'invoice-38': {'constraints': ['If the organization is designated as an invoice recipient, it must provide exactly '
                                'one city, and this city value must be formatted as a standard text string with a '
                                'maximum length of thirty-five characters.',
                                'If the organization does not hold the invoice recipient role, it is entirely exempt '
                                'from this condition.'],
                'no_initial_target': ['C1', 'C2'],
                'replies': [('{\n'
                             '  "constraints": [\n'
                             '    {\n'
                             '      "text": "If the organization is designated as an invoice recipient, it must '
                             'provide exactly one city, and this city value must be formatted as a standard text '
                             'string with a maximum length of thirty-five characters.",\n'
                             '      "logical_operator": "IF_THEN"\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "If the organization does not hold the invoice recipient role, it is '
                             'entirely exempt from this condition.",\n'
                             '      "logical_operator": "IF_THEN"\n'
                             '    }\n'
                             '  ],\n'
                             '  "excluded_statements": [\n'
                             '    {\n'
                             '      "text": "When defining a Formal Organization, specific data curation rules apply '
                             "to ensure the proper specification of the invoice recipient's city, which corresponds to "
                             'data element 3164 for the NAD+IV segment.",\n'
                             '      "reason": "NO_CONSTRAINT"\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The validation logic dictates a conditional requirement based on the '
                             'organization\'s specific role.",\n'
                             '      "reason": "NO_CONSTRAINT"\n'
                             '    }\n'
                             '  ]\n'
                             '}',
                             'stop'),
                            ('{"constraints": [{"text": "If the organization does not hold the invoice recipient role, '
                             'it is entirely exempt from this condition.", "logical_operator": "IF_THEN"}, {"text": '
                             '"validation errors only trigger when the city data is genuinely missing for an actual '
                             'invoicee.", "logical_operator": null}], "excluded_statements": []}',
                             'stop')],
                'requirement': 'When defining a Formal Organization, specific data curation rules apply to ensure the '
                               "proper specification of the invoice recipient's city, which corresponds to data "
                               'element 3164 for the NAD+IV segment. The validation logic dictates a conditional '
                               "requirement based on the organization's specific role. If the organization is "
                               'designated as an invoice recipient, it must provide exactly one city. This city value '
                               'must be formatted as a standard text string and is strictly limited to a maximum '
                               'length of thirty-five characters. Alternatively, if the organization does not hold the '
                               'invoice recipient role, it is entirely exempt from this condition, ensuring that '
                               'validation errors only trigger when the city data is genuinely missing for an actual '
                               'invoicee.'},
 'invoice-44': {'constraints': ['If the organization is designated with a Delivery Party role, it is strictly required '
                                'to provide exactly one Global Location Number.',
                                'This Global Location Number must be formatted as a single integer that is exactly '
                                'thirteen digits in length.',
                                'If the organization is not acting in the capacity of a delivery party, this strict '
                                'location number constraint is waived and the system will not require the '
                                'thirteen-digit identifier.'],
                'no_initial_target': ['C2'],
                'replies': [('{\n'
                             '  "constraints": [\n'
                             '    {\n'
                             '      "text": "If the organization is designated with a Delivery Party role, it is '
                             'strictly required to provide exactly one Global Location Number.",\n'
                             '      "logical_operator": "IF_THEN"\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "This Global Location Number must be formatted as a single integer that is '
                             'exactly thirteen digits in length.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "If the organization is not acting in the capacity of a delivery party, '
                             'this strict location number constraint is waived and the system will not require the '
                             'thirteen-digit identifier.",\n'
                             '      "logical_operator": "IF_THEN"\n'
                             '    }\n'
                             '  ],\n'
                             '  "excluded_statements": [\n'
                             '    {\n'
                             '      "text": "When defining a Formal Organization, specific validation rules apply to '
                             'ensure the proper specification of delivery addresses.",\n'
                             '      "reason": "NO_CONSTRAINT"\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "Failing to provide this identifier will result in a missing data element '
                             'error specifically for the NAD+DP segment.",\n'
                             '      "reason": "NOT_VALIDATION"\n'
                             '    }\n'
                             '  ]\n'
                             '}',
                             'stop')],
                'requirement': 'When defining a Formal Organization, specific validation rules apply to ensure the '
                               'proper specification of delivery addresses. If the organization is designated with a '
                               'Delivery Party role, it is strictly required to provide exactly one Global Location '
                               'Number. Failing to provide this identifier will result in a missing data element error '
                               'specifically for the NAD+DP segment. To be considered valid, this Global Location '
                               'Number must be formatted as a single integer that is exactly thirteen digits in '
                               'length. However, if the organization is not acting in the capacity of a delivery '
                               'party, this strict location number constraint is waived and the system will not '
                               'require the thirteen-digit identifier.'},
 'invoice-50': {'constraints': ['When defining an item record, you must provide exactly one net price for the '
                                'individual article.',
                                'The price itself must be formatted as a decimal number.',
                                'The price itself is strictly limited to a maximum length of thirteen characters.'],
                'no_initial_target': ['C2', 'C3'],
                'replies': [('{\n'
                             '  "constraints": [\n'
                             '    {\n'
                             '      "text": "When defining an item record, you must provide exactly one net price for '
                             'the individual article.",\n'
                             '      "logical_operator": "IF_THEN"\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The price itself must be formatted as a decimal number.",\n'
                             '      "logical_operator": null\n'
                             '    },\n'
                             '    {\n'
                             '      "text": "The price itself is strictly limited to a maximum length of thirteen '
                             'characters.",\n'
                             '      "logical_operator": null\n'
                             '    }\n'
                             '  ],\n'
                             '  "excluded_statements": [\n'
                             '    {\n'
                             '      "text": "This mandatory value is required to fulfill the PRI+AAA segment, ensuring '
                             'the item\'s net price is explicitly indicated.",\n'
                             '      "reason": "NO_CONSTRAINT"\n'
                             '    }\n'
                             '  ]\n'
                             '}',
                             'stop')],
                'requirement': 'When defining an item record, you must provide exactly one net price for the '
                               'individual article. This mandatory value is required to fulfill the PRI+AAA segment, '
                               "ensuring the item's net price is explicitly indicated. The price itself must be "
                               'formatted as a decimal number and is strictly limited to a maximum length of thirteen '
                               'characters.'},
 'snik-1': {'constraints': ['Every entity type must have at least one human-readable label.',
                            'Every entity type is strictly limited to a specific set of allowed attributes.',
                            'No arbitrary information can be added.'],
            'no_initial_target': ['C3'],
            'replies': [('{\n'
                         '  "constraints": [\n'
                         '    {\n'
                         '      "text": "Every entity type must have at least one human-readable label.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "Every entity type is strictly limited to a specific set of allowed '
                         'attributes.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "No arbitrary information can be added.",\n'
                         '      "logical_operator": null\n'
                         '    }\n'
                         '  ],\n'
                         '  "excluded_statements": [\n'
                         '    {\n'
                         '      "text": "It may include entity type components and indicate what it is based on.",\n'
                         '      "reason": "NOT_VALIDATION"\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "an entity type is also permitted to use standard top-level properties and '
                         'specific connections to describe what it communicates with, the functions it supports, its '
                         'associated software product, and its typical features.",\n'
                         '      "reason": "NOT_VALIDATION"\n'
                         '    }\n'
                         '  ]\n'
                         '}',
                         'stop')],
            'requirement': 'Every entity type must have at least one human-readable label and is strictly limited to a '
                           'specific set of allowed attributes. It may include entity type components and indicate '
                           'what it is based on. While no arbitrary information can be added, an entity type is also '
                           'permitted to use standard top-level properties and specific connections to describe what '
                           'it communicates with, the functions it supports, its associated software product, and its '
                           'typical features.'},
 'snik-7': {'constraints': ['Every top class must be categorized as exactly one of three things: an entity type, a '
                            'function, or a role.',
                            'An entity type may only include a label.',
                            'An entity type may only include entity type components.',
                            'An entity type may only include information about what it is based on.',
                            'An entity type must not include traits like software products, typical features, '
                            'supported functions, or communication with other components.',
                            'A function is restricted to having a label, function components, and relationships '
                            'showing that it uses, updates, increases, or decreases an entity type.',
                            'A role is limited to having a label, role components, and details about its duties, such '
                            'as being involved in a task, being responsible for another role, function, or entity '
                            'type, or having the authority to approve functions and entity types.',
                            'An entity type may only include a label, entity type components, and information about '
                            'what it is based on.',
                            'An entity type must not include software products.',
                            'An entity type must not include typical features.',
                            'An entity type must not include supported functions.',
                            'An entity type must not include communication with other components.'],
            'no_initial_target': [],
            'replies': [('{\n'
                         '  "constraints": [\n'
                         '    {\n'
                         '      "text": "Every top class must be categorized as exactly one of three things: an entity '
                         'type, a function, or a role.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "An entity type may only include a label, entity type components, and '
                         'information about what it is based on.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "An entity type must not include software products.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "An entity type must not include typical features.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "An entity type must not include supported functions.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "An entity type must not include communication with other components.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "A function is restricted to having a label, function components, and '
                         'relationships showing that it uses, updates, increases, or decreases an entity type.",\n'
                         '      "logical_operator": null\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "A role is limited to having a label, role components, and details about its '
                         'duties, such as being involved in a task, being responsible for another role, function, or '
                         'entity type, or having the authority to approve functions and entity types.",\n'
                         '      "logical_operator": null\n'
                         '    }\n'
                         '  ],\n'
                         '  "excluded_statements": [\n'
                         '    {\n'
                         '      "text": "Any top class can be linked to other concepts through exact, close, related, '
                         'broader, or narrower matches, and can be marked as a homonym.",\n'
                         '      "reason": "NO_CONSTRAINT"\n'
                         '    },\n'
                         '    {\n'
                         '      "text": "Beyond these matching links, each category is strictly limited in what '
                         'characteristics it can have.",\n'
                         '      "reason": "NO_CONSTRAINT"\n'
                         '    }\n'
                         '  ]\n'
                         '}',
                         'stop'),
                        ('{"constraints": [{"text": "An entity type may only include a label.", "logical_operator": '
                         'null}, {"text": "An entity type may only include entity type components.", '
                         '"logical_operator": null}, {"text": "An entity type may only include information about what '
                         'it is based on.", "logical_operator": null}, {"text": "An entity type must not include '
                         'traits like software products, typical features, supported functions, or communication with '
                         'other components.", "logical_operator": null}], "excluded_statements": []}',
                         'stop')],
            'requirement': 'Every top class must be categorized as exactly one of three things: an entity type, a '
                           'function, or a role. Any top class can be linked to other concepts through exact, close, '
                           'related, broader, or narrower matches, and can be marked as a homonym. Beyond these '
                           'matching links, each category is strictly limited in what characteristics it can have. An '
                           'entity type may only include a label, entity type components, and information about what '
                           'it is based on, while specifically ignoring traits like software products, typical '
                           'features, supported functions, or communication with other components. A function is '
                           'restricted to having a label, function components, and relationships showing that it uses, '
                           'updates, increases, or decreases an entity type. Similarly, a role is limited to having a '
                           'label, role components, and details about its duties, such as being involved in a task, '
                           'being responsible for another role, function, or entity type, or having the authority to '
                           'approve functions and entity types.'}}
