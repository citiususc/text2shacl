"""The one default sampling temperature: 0.0 for every interface — CLI, Python, API, the run configuration and
the provider adapters called directly. An explicit value still wins. 0.0 asks for the provider's most deterministic
decoding; it does not guarantee identical outputs (the provider may still vary)."""
DEFAULT_TEMPERATURE = 0.0
