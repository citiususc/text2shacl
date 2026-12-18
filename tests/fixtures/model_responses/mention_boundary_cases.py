"""Persisted Mention Extractor replies (NL2SHACL, GPT-OSS-120B, ``ontology-mention-extractor-prompt/1``), kept
verbatim so that ``tests/test_mention_boundaries.py`` replays them without the experiment directory and without a
model. Read once from ``the recorded regression fixture<run>/cases/<id>/trace/model_io.jsonl`` (role
``ontology_mention_extractor``: the constraint id and ``scope_text`` of the INPUT, and the reply content).

chemrof-15  frame "a chemical mixture"; local texts "It may include...", "The record allows..."; datatype ("string",
            "boolean value"), example values as INDIVIDUAL ("nickel", "CH2O"), pattern characters ("uppercase letters").
invoice-50  frame "an item record"; "The price itself must be formatted as a decimal number."; "... a maximum length
            of thirteen characters."
dbpedia-6   no frame; "A film's rating must be an integer between 1 and 5."
snik-1      no frame; C3 "No arbitrary information can be added." names nothing it is about.

The requirements of chemrof-15, invoice-50 and snik-1 and their Decomposer replies are ``inherited_scope_cases``'.
"""

MENTION_REPLIES = {'chemrof-15': {'C1': {'scope_text': 'Every chemical mixture must specify exactly one string-based identifier.',
                       'reply': '{"mentions": [{"text": "chemical mixture", "start": 6, "end": 22, "expected_kind": '
                                '"CLASS"}, {"text": "string-based identifier", "start": 48, "end": 71, '
                                '"expected_kind": "PROPERTY"}]}'},
                'C2': {'scope_text': 'It may include at most one standard string-based name, such as nickel or '
                                     'carbon-16.',
                       'reply': '{"mentions": [{"text": "standard string-based name", "start": 27, "end": 53, '
                                '"expected_kind": "PROPERTY"}, {"text": "nickel", "start": 63, "end": 69, '
                                '"expected_kind": "INDIVIDUAL"}, {"text": "carbon-16", "start": 73, "end": 82, '
                                '"expected_kind": "INDIVIDUAL"}]}'},
                'C3': {'scope_text': 'It may include at most one string representing its IUPAC name.',
                       'reply': '{"mentions": [{"text": "string", "start": 27, "end": 33, "expected_kind": "CLASS"}, '
                                '{"text": "IUPAC name", "start": 51, "end": 61, "expected_kind": "PROPERTY"}]}'},
                'C4': {'scope_text': 'The mixture can be categorized under at most one general type.',
                       'reply': '{"mentions": [{"text": "mixture", "start": 4, "end": 11, "expected_kind": "CLASS"}, '
                                '{"text": "general type", "start": 49, "end": 61, "expected_kind": "CLASS"}]}'},
                'C5': {'scope_text': 'The mixture may define at most one hierarchical relationship to an ontology '
                                     'class, formatted as an internal nested record, to indicate whether it is a '
                                     'subtype of a broader grouping or classified by a specific element.',
                       'reply': '{\n'
                                '  "mentions": [\n'
                                '    {\n'
                                '      "text": "mixture",\n'
                                '      "start": 4,\n'
                                '      "end": 11,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "hierarchical relationship",\n'
                                '      "start": 35,\n'
                                '      "end": 60,\n'
                                '      "expected_kind": "PROPERTY"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "ontology class",\n'
                                '      "start": 67,\n'
                                '      "end": 81,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "internal nested record",\n'
                                '      "start": 99,\n'
                                '      "end": 121,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "subtype",\n'
                                '      "start": 151,\n'
                                '      "end": 158,\n'
                                '      "expected_kind": "PROPERTY"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "broader grouping",\n'
                                '      "start": 164,\n'
                                '      "end": 180,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "specific element",\n'
                                '      "start": 200,\n'
                                '      "end": 216,\n'
                                '      "expected_kind": "INDIVIDUAL"\n'
                                '    }\n'
                                '  ]\n'
                                '}'},
                'C6': {'scope_text': 'It can specify at most one chemical role, which must also be structured as an '
                                     'internal nested record.',
                       'reply': '{\n'
                                '  "mentions": [\n'
                                '    {\n'
                                '      "text": "chemical role",\n'
                                '      "start": 27,\n'
                                '      "end": 40,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "internal nested record",\n'
                                '      "start": 78,\n'
                                '      "end": 100,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    }\n'
                                '  ]\n'
                                '}'},
                'C7': {'scope_text': 'The record allows for at most one empirical formula where numbers denote the '
                                     'relative proportion of atoms, such as CH2O for glucose.',
                       'reply': '{\n'
                                '  "mentions": [\n'
                                '    {\n'
                                '      "text": "empirical formula",\n'
                                '      "start": 34,\n'
                                '      "end": 51,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "numbers",\n'
                                '      "start": 58,\n'
                                '      "end": 65,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "relative proportion",\n'
                                '      "start": 77,\n'
                                '      "end": 96,\n'
                                '      "expected_kind": "PROPERTY"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "atoms",\n'
                                '      "start": 100,\n'
                                '      "end": 105,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "CH2O",\n'
                                '      "start": 115,\n'
                                '      "end": 119,\n'
                                '      "expected_kind": "INDIVIDUAL"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "glucose",\n'
                                '      "start": 124,\n'
                                '      "end": 131,\n'
                                '      "expected_kind": "INDIVIDUAL"\n'
                                '    }\n'
                                '  ]\n'
                                '}'},
                'C8': {'scope_text': 'The mixture can have at most one overall InChI string.',
                       'reply': '{\n'
                                '  "mentions": [\n'
                                '    {\n'
                                '      "text": "mixture",\n'
                                '      "start": 4,\n'
                                '      "end": 11,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "InChI string",\n'
                                '      "start": 41,\n'
                                '      "end": 53,\n'
                                '      "expected_kind": "PROPERTY"\n'
                                '    }\n'
                                '  ]\n'
                                '}'},
                'C9': {'scope_text': 'The mixture may have at most one InChI chemical sublayer representing the main '
                                     'chemical formula.',
                       'reply': '{"mentions": [{"text": "mixture", "start": 4, "end": 11, "expected_kind": "CLASS"}, '
                                '{"text": "InChI chemical sublayer", "start": 33, "end": 56, "expected_kind": '
                                '"CLASS"}, {"text": "main chemical formula", "start": 74, "end": 95, '
                                '"expected_kind": "PROPERTY"}]}'},
                'C10': {'scope_text': 'The InChI chemical sublayer must strictly consist of uppercase letters, '
                                      'numbers, and periods.',
                        'reply': '{"mentions": [{"text": "InChI chemical sublayer", "start": 4, "end": 27, '
                                 '"expected_kind": "CLASS"}, {"text": "uppercase letters", "start": 53, "end": 70, '
                                 '"expected_kind": "CLASS"}, {"text": "numbers", "start": 72, "end": 79, '
                                 '"expected_kind": "CLASS"}, {"text": "periods", "start": 85, "end": 92, '
                                 '"expected_kind": "CLASS"}]}'},
                'C11': {'scope_text': 'It may feature at most one InChI atom connections sublayer to describe how '
                                      'non-hydrogen atoms are bonded in sequence.',
                        'reply': '{\n'
                                 '  "mentions": [\n'
                                 '    {\n'
                                 '      "text": "InChI atom connections sublayer",\n'
                                 '      "start": 27,\n'
                                 '      "end": 58,\n'
                                 '      "expected_kind": "CLASS"\n'
                                 '    },\n'
                                 '    {\n'
                                 '      "text": "non-hydrogen atoms",\n'
                                 '      "start": 75,\n'
                                 '      "end": 93,\n'
                                 '      "expected_kind": "CLASS"\n'
                                 '    }\n'
                                 '  ]\n'
                                 '}'},
                'C12': {'scope_text': 'The InChI atom connections sublayer must always begin with the lowercase '
                                      'letter c.',
                        'reply': '{"mentions": [{"text": "InChI atom connections sublayer", "start": 4, "end": 35, '
                                 '"expected_kind": "CLASS"}]}'},
                'C13': {'scope_text': 'A single boolean value can be provided to indicate whether the chemical '
                                      'mixture is a radical.',
                        'reply': '{"mentions": [{"text": "boolean value", "start": 9, "end": 22, "expected_kind": '
                                 '"CLASS"}, {"text": "chemical mixture", "start": 63, "end": 79, "expected_kind": '
                                 '"CLASS"}, {"text": "radical", "start": 85, "end": 92, "expected_kind": '
                                 '"CLASS"}]}'}},
 'invoice-50': {'C1': {'scope_text': 'When defining an item record, you must provide exactly one net price for the '
                                     'individual article.',
                       'reply': '{"mentions": [{"text": "item record", "start": 17, "end": 28, "expected_kind": '
                                '"CLASS"}, {"text": "net price", "start": 59, "end": 68, "expected_kind": '
                                '"PROPERTY"}, {"text": "individual article", "start": 77, "end": 95, '
                                '"expected_kind": "INDIVIDUAL"}]}'},
                'C2': {'scope_text': 'The price itself must be formatted as a decimal number.',
                       'reply': '{"mentions": [{"text": "price", "start": 4, "end": 9, "expected_kind": "PROPERTY"}, '
                                '{"text": "decimal number", "start": 40, "end": 54, "expected_kind": "CLASS"}]}'},
                'C3': {'scope_text': 'The price itself is strictly limited to a maximum length of thirteen '
                                     'characters.',
                       'reply': '{\n'
                                '  "mentions": [\n'
                                '    {\n'
                                '      "text": "price",\n'
                                '      "start": 4,\n'
                                '      "end": 9,\n'
                                '      "expected_kind": "PROPERTY"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "length",\n'
                                '      "start": 50,\n'
                                '      "end": 56,\n'
                                '      "expected_kind": "PROPERTY"\n'
                                '    },\n'
                                '    {\n'
                                '      "text": "characters",\n'
                                '      "start": 69,\n'
                                '      "end": 79,\n'
                                '      "expected_kind": "CLASS"\n'
                                '    }\n'
                                '  ]\n'
                                '}'}},
 'dbpedia-6': {'C1': {'scope_text': "A film's rating must be an integer between 1 and 5.",
                      'reply': '{"mentions": [{"text": "film", "start": 2, "end": 6, "expected_kind": "CLASS"}, '
                               '{"text": "rating", "start": 9, "end": 15, "expected_kind": "PROPERTY"}, {"text": '
                               '"integer", "start": 27, "end": 34, "expected_kind": "CLASS"}]}'}},
 'snik-1': {'C1': {'scope_text': 'Every entity type must have at least one human-readable label.',
                   'reply': '{"mentions": [{"text": "entity type", "start": 6, "end": 17, "expected_kind": "CLASS"}, '
                            '{"text": "human-readable label", "start": 41, "end": 61, "expected_kind": '
                            '"PROPERTY"}]}'},
            'C2': {'scope_text': 'Every entity type is strictly limited to a specific set of allowed attributes.',
                   'reply': '{"mentions": [{"text": "entity type", "start": 6, "end": 17, "expected_kind": "CLASS"}, '
                            '{"text": "allowed attributes", "start": 59, "end": 77, "expected_kind": "PROPERTY"}]}'},
            'C3': {'scope_text': 'No arbitrary information can be added.',
                   'reply': '{"mentions": [{"text": "information", "start": 13, "end": 24, "expected_kind": '
                            '"CLASS"}]}'}}}

DBPEDIA_6_REQUIREMENT = "A film's rating must be an integer between 1 and 5."
