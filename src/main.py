"""
main.py

Entry point for the text2shacl pipeline.

Parses command-line arguments, validates input files, builds the RAG retriever,
runs the multi-agent SHACL generation pipeline, and writes the post-processed
output to a Turtle file.

Usage:
    python3 src/main.py <html_file> --ontology <ontology.ttl> [options]

Output:
    out/generated_shapes/<guide_slug>/<guide_slug>_<model_tag>_t<temp>[_without_astrea].ttl

See README.md for the full list of arguments and example commands.
"""

import argparse
import os
import re
import time

from dotenv import load_dotenv
from rdflib import Graph

from utils import process_shacl
from Logger import logger

load_dotenv()

# ---------------------------------------------------------------------------
# Paths — anchored to project root so the module works regardless of the
# working directory from which the process is launched.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROMPTS_DIR  = os.path.join(_PROJECT_ROOT, "src", "prompts")
_OUTPUT_DIR   = os.path.join(_PROJECT_ROOT, "out", "generated_shapes")


# ---------------------------------------------------------------------------
# Model tag helpers
# ---------------------------------------------------------------------------
_MODEL_ID_TO_TAG: dict[str, str] = {
    "meta-llama/Llama-3.3-70B-Instruct":        "llama3_3_70b",
    "openai/gpt-oss-120b":                       "gpt-oss-120b",
    "Qwen/Qwen3-Next-80B-A3B-Instruct":          "qwen3-next80b-a3b-instruct",
    "mistralai/Mixtral-8x7B-Instruct-v0.1":      "mixtral-8x7b",
    "google/gemma-3-12b-it":                     "gemma_3_12b",
    "Qwen/Qwen3-Embedding-0.6B":                 "qwen3_embedding_0_6b",
}


def _safe_tag(s: str, max_len: int = 60) -> str:
    """Normalise a model ID or Databricks endpoint name to a safe filename tag."""
    s = s.strip()
    if s.startswith("databricks-"):
        s = s[len("databricks-"):]
    s = _MODEL_ID_TO_TAG.get(s, s)
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", s)
    return s[:max_len].strip("-") or "model"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _start_time = time.time()

    parser = argparse.ArgumentParser(
        description="Generate SHACL constraints from an HTML guide using RAG + multi-agent refinement."
    )

    parser.add_argument(
        "file",
        help="Path to the input RINF Application Guide HTML file.",
    )
    parser.add_argument(
        "--ontology",
        type=str,
        required=True,
        help="Path to the ERA OWL ontology file (.ttl).",
    )
    parser.add_argument(
        "--astrea",
        type=str,
        default=None,
        help="Path to the Astrea baseline SHACL shapes file (.ttl). Optional — "
             "if omitted the pipeline runs without the Astrea agent.",
    )
    parser.add_argument(
        "--html_version",
        type=str,
        default="3.2.1",
        choices=["3.2.1", "1.6.1"],
        help="Version of the input HTML format (default: 3.2.1).",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="databricks-gpt-oss-120b",
        help="LLM model ID — HuggingFace (org/name) or Databricks short name.",
    )
    parser.add_argument(
        "--vision_model",
        type=str,
        default="databricks-gemma-3-12b",
        help="Vision model for image description — Databricks short name or HuggingFace ID.",
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="Qwen/Qwen3-Embedding-0.6B",
        help="Embedding model for RAG indexing — HuggingFace ID or Databricks short name.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.5,
        help="Sampling temperature for generation (default: 0.5).",
    )
    parser.add_argument(
        "--prompting_technique",
        type=str,
        default="multiagent",
        help="Prompt file stem under src/prompts/ (without .json). Default: multiagent.",
    )
    parser.add_argument(
        "--force_process",
        action="store_true",
        help="Force full RAG reprocessing even if a cache exists.",
    )
    parser.add_argument(
        "--verbosity",
        type=int,
        default=1,
        choices=[0, 1, 2, 3],
        help="Log verbosity: 0=errors only, 1=warnings, 2=info, 3=debug (default: 1).",
    )

    args = parser.parse_args()

    logger.set_verbosity(args.verbosity)
    logger.info("Starting SHACL generation pipeline.")
    logger.debug(f"Parsed arguments: {args}")

    # Validate inputs
    if not os.path.isfile(args.file):
        parser.error(f"Input file does not exist: {args.file}")
    if not os.path.isfile(args.ontology):
        parser.error(f"Ontology file does not exist: {args.ontology}")
    if args.astrea is not None and not os.path.isfile(args.astrea):
        parser.error(f"Astrea shapes file does not exist: {args.astrea}")

    prompt_file = os.path.join(_PROMPTS_DIR, f"{args.prompting_technique}.json")
    if not os.path.isfile(prompt_file):
        parser.error(
            f"Prompt file not found: {prompt_file}\n"
            f"Make sure 'src/prompts/{args.prompting_technique}.json' exists."
        )

    logger.info("Input files validated successfully.")
    logger.info(f"HTML version: {args.html_version}")

    from rag import load_retriever
    from multiagent import run_shacl_generation

    logger.info("Loading ontology graph...")
    ontology_graph = Graph()
    ontology_graph.parse(args.ontology, format="turtle")
    logger.debug(f"Ontology graph loaded from: {args.ontology}")

    logger.info("Loading Astrea shapes graph...")
    if args.astrea is not None:
        astrea_graph = Graph()
        astrea_graph.parse(args.astrea, format="turtle")
        logger.debug(f"Astrea graph loaded from: {args.astrea}")
    else:
        astrea_graph = None
        logger.info("No Astrea shapes file provided — running without baseline shapes.")

    logger.info("Building RAG retriever...")
    retriever = load_retriever(
        file=args.file,
        force_process=args.force_process,
        html_version=args.html_version,
        text_model_id=args.llm_model,
        vision_model_id=args.vision_model,
        embedding_model_id=args.embedding_model,
        model_temperature=args.temperature,
    )

    logger.info("Running multi-agent SHACL generation...")
    shacl_constraints = run_shacl_generation(
        ontology_graph=ontology_graph,
        astrea_graph=astrea_graph,
        retriever=retriever,
        llm_model_id=args.llm_model,
        temperature=args.temperature,
        prompting_technique=args.prompting_technique,
    )

    # Build output path
    output_base   = os.path.splitext(os.path.basename(args.file))[0]
    output_base   = re.sub(r"[^a-z0-9-]", "-", output_base.lower())
    llm_tag       = _safe_tag(args.llm_model)
    astrea_suffix = "" if args.astrea is not None else "_without_astrea"
    output_file   = os.path.join(
        _OUTPUT_DIR,
        output_base,
        f"{output_base}_{llm_tag}_t{args.temperature:.2f}{astrea_suffix}.ttl",
    )

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    logger.info(f"Writing SHACL output to: {output_file}")
    process_shacl(shacl_constraints, output_file)

    logger.info("Pipeline finished successfully.")

    _elapsed = time.time() - _start_time
    _hours, _rem = divmod(_elapsed, 3600)
    _minutes, _seconds = divmod(_rem, 60)
    logger.info(f"Total execution time: {int(_hours):02d}h {int(_minutes):02d}m {_seconds:.2f}s")