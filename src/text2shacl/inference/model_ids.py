"""Model identifiers as each backend names them. Neutral ground (no provider is imported): the chat template
registry (``text2shacl.inference.chat_template``) and the Databricks adapter share one normalization."""

from __future__ import annotations


def normalize_databricks_model_id(model_id: str) -> str:
    """Return the AI Gateway model id expected by Databricks.

    The UI intentionally shows short names such as ``gemma-3-12b``. The
    Databricks OpenAI-compatible AI Gateway expects ``system.ai.gemma-3-12b``.
    Legacy ``databricks-*`` names are also accepted and converted.
    """
    clean = str(model_id or "").strip()
    if not clean or "/" in clean:
        return clean
    if clean.startswith("system.ai."):
        return clean
    if clean.startswith("databricks-") and clean != "databricks-genie":
        clean = clean[len("databricks-"):]
    return f"system.ai.{clean}"
