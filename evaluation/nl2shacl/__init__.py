"""NL2SHACL-Bench (NL2SHACL-Dataset), adapted to Text2SHACL's public contract.

``dataset`` loads the generation inputs of the frozen dataset (descriptions
and ontology snippets, never the reference SHACL); ``ontology_adapter`` turns
one ontology snippet into a minimal ontology and supplementary values;
``adapter`` makes one case a public ``GenerationRequest``; ``runner`` executes
the selected cases through any registered system and records predictions,
results and inputs (generation only, no evaluation).
"""
