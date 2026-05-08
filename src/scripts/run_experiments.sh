#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# run_experiments.sh
#
# Run all experiments for:
#   - RINF Application Guide v3.2.1
#   - RINF Application Guide v1.6.1 from PDF
#
# Version-specific resources:
#   v3.2.1:
#     resources/knowledge/ontology.ttl
#     resources/knowledge/astrea-shapes.ttl
#     resources/knowledge/era-shapes.ttl
#
#   v1.6.1:
#     resources/knowledge/previous_version/ontology.ttl
#     resources/knowledge/previous_version/astrea-shapes.ttl
#     resources/knowledge/previous_version/era-shapes.ttl
#
# Outputs are written by main.py to:
#   out/generated_shapes/{version_slug}/{version_slug}_{model_tag}_t{temp}[_without_astrea].ttl
#
# Logs are written to:
#   out/logs/{version_log_tag}_{model_tag}_t{temp}[_without_astrea].txt
#
# Usage:
#   chmod +x src/scripts/run_experiments.sh
#   ./src/scripts/run_experiments.sh
#
# Optional:
#   TEMPERATURE=0.3 ./src/scripts/run_experiments.sh
#   VERBOSITY=2 ./src/scripts/run_experiments.sh
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${PROJECT_ROOT}"

# ---------------------------------------------------------------------------
# Common configuration
# ---------------------------------------------------------------------------

VISION_MODEL="gemma_3_12b"
EMBEDDING_MODEL="Qwen/Qwen3-Embedding-0.6B"
TEMPERATURE="${TEMPERATURE:-0.5}"
TEMP_TAG="$(printf "%.2f" "${TEMPERATURE}")"
PROMPTING_TECHNIQUE="${PROMPTING_TECHNIQUE:-multiagent}"
VERBOSITY="${VERBOSITY:-3}"

# ---------------------------------------------------------------------------
# Version-specific knowledge resources
# ---------------------------------------------------------------------------

ONTOLOGY_V321="resources/knowledge/ontology.ttl"
ASTREA_V321="resources/knowledge/astrea-shapes.ttl"
GOLD_STANDARD_V321="resources/knowledge/era-shapes.ttl"

ONTOLOGY_V161="resources/knowledge/previous_version/ontology.ttl"
ASTREA_V161="resources/knowledge/previous_version/astrea-shapes.ttl"
GOLD_STANDARD_V161="resources/knowledge/previous_version/era-shapes.ttl"

# ---------------------------------------------------------------------------
# Input documents
# ---------------------------------------------------------------------------

GUIDE_V321="resources/content/rinf_application_guide_v3.2.1.html"
GUIDE_V161="resources/content/previous_version/rinf_application_guide_v1.6.1-from-pdf.html"

# Fallbacks for common alternative filenames of the v1.6.1 guide.
if [[ ! -f "${GUIDE_V161}" ]]; then
  for candidate in \
    "resources/content/previous_version/rinf_application_guide_v1.6.1_from_pdf.html" \
    "resources/content/previous_version/rinf-application-guide-v1-6-1-from-pdf.html" \
    "resources/content/rinf_application_guide_v1.6.1-from-pdf.html" \
    "resources/content/rinf-application-guide-v1-6-1-from-pdf.html"
  do
    if [[ -f "${candidate}" ]]; then
      GUIDE_V161="${candidate}"
      break
    fi
  done
fi

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

check_file_exists() {
  local path="$1"
  local label="$2"

  if [[ ! -f "${path}" ]]; then
    echo "[ERROR] ${label} not found: ${path}" >&2
    exit 1
  fi
}

check_file_exists "${GUIDE_V321}"        "v3.2.1 guide"
check_file_exists "${GUIDE_V161}"        "v1.6.1 guide"
check_file_exists "${ONTOLOGY_V321}"     "v3.2.1 ontology"
check_file_exists "${ASTREA_V321}"       "v3.2.1 Astrea baseline"
check_file_exists "${GOLD_STANDARD_V321}" "v3.2.1 gold standard"
check_file_exists "${ONTOLOGY_V161}"     "v1.6.1 ontology"
check_file_exists "${ASTREA_V161}"       "v1.6.1 Astrea baseline"
check_file_exists "${GOLD_STANDARD_V161}" "v1.6.1 gold standard"

mkdir -p \
  "out/generated_shapes/rinf-application-guide-v3-2-1" \
  "out/generated_shapes/rinf-application-guide-v1-6-1-from-pdf" \
  "out/logs"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

MODELS=(
  "gemma_3_12b"
  "databricks-gpt-oss-120b"
  "databricks-meta-llama-3-3-70b-instruct"
  "databricks-qwen3-next-80b-a3b-instruct"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

model_tag() {
  local model="$1"

  case "${model}" in
    "gemma_3_12b")
      echo "gemma-3-12b" ;;
    "databricks-gpt-oss-120b")
      echo "gpt-oss-120b" ;;
    "databricks-meta-llama-3-3-70b-instruct")
      echo "meta-llama-3-3-70b-instruct" ;;
    "databricks-qwen3-next-80b-a3b-instruct")
      echo "qwen3-next-80b-a3b-instruct" ;;
    *)
      echo "${model}" \
        | sed 's#^databricks-##' \
        | sed 's#[/:]#-#g' \
        | sed 's#_#-#g' ;;
  esac
}

version_log_tag() {
  local html_version="$1"

  case "${html_version}" in
    "3.2.1")
      echo "rinf_application_guide_v3-2-1" ;;
    "1.6.1")
      echo "rinf_application_guide_v1-6-1-from-pdf" ;;
    *)
      echo "rinf_application_guide_v${html_version}" \
        | sed 's#\.#-#g' \
        | sed 's#[/:]#-#g' ;;
  esac
}

build_log_file() {
  local html_version="$1"
  local model="$2"
  local without_astrea="$3"

  local vtag mtag suffix
  vtag="$(version_log_tag "${html_version}")"
  mtag="$(model_tag "${model}")"
  suffix=""

  if [[ "${without_astrea}" == "true" ]]; then
    suffix="_without_astrea"
  fi

  echo "out/logs/${vtag}_${mtag}_t${TEMP_TAG}${suffix}.txt"
}

run_with_astrea() {
  local guide_file="$1"
  local html_version="$2"
  local ontology="$3"
  local astrea="$4"
  local model="$5"

  local log_file
  log_file="$(build_log_file "${html_version}" "${model}" "false")"

  echo
  echo "================================================================"
  echo "Running WITH Astrea"
  echo "Guide version : ${html_version}"
  echo "Guide file    : ${guide_file}"
  echo "Ontology      : ${ontology}"
  echo "Astrea        : ${astrea}"
  echo "Model         : ${model}"
  echo "Temperature   : ${TEMP_TAG}"
  echo "Log           : ${log_file}"
  echo "================================================================"

  python3 src/main.py "${guide_file}" \
    --html_version "${html_version}" \
    --ontology "${ontology}" \
    --astrea "${astrea}" \
    --llm_model "${model}" \
    --vision_model "${VISION_MODEL}" \
    --embedding_model "${EMBEDDING_MODEL}" \
    --temperature "${TEMPERATURE}" \
    --prompting_technique "${PROMPTING_TECHNIQUE}" \
    --verbosity "${VERBOSITY}" \
    > "${log_file}" 2>&1

  echo "Completed. Log saved to: ${log_file}"
}

run_without_astrea() {
  local guide_file="$1"
  local html_version="$2"
  local ontology="$3"
  local model="$4"

  local log_file
  log_file="$(build_log_file "${html_version}" "${model}" "true")"

  echo
  echo "================================================================"
  echo "Running WITHOUT Astrea"
  echo "Guide version : ${html_version}"
  echo "Guide file    : ${guide_file}"
  echo "Ontology      : ${ontology}"
  echo "Model         : ${model}"
  echo "Temperature   : ${TEMP_TAG}"
  echo "Log           : ${log_file}"
  echo "================================================================"

  python3 src/main.py "${guide_file}" \
    --html_version "${html_version}" \
    --ontology "${ontology}" \
    --llm_model "${model}" \
    --vision_model "${VISION_MODEL}" \
    --embedding_model "${EMBEDDING_MODEL}" \
    --temperature "${TEMPERATURE}" \
    --prompting_technique "${PROMPTING_TECHNIQUE}" \
    --verbosity "${VERBOSITY}" \
    > "${log_file}" 2>&1

  echo "Completed. Log saved to: ${log_file}"
}

run_all_for_version() {
  local guide_file="$1"
  local html_version="$2"
  local ontology="$3"
  local astrea="$4"
  local gold_standard="$5"

  echo
  echo "################################################################"
  echo "Running experiments for RINF Application Guide v${html_version}"
  echo "Guide file    : ${guide_file}"
  echo "Ontology      : ${ontology}"
  echo "Astrea        : ${astrea}"
  echo "Gold standard : ${gold_standard}"
  echo "################################################################"

  for model in "${MODELS[@]}"; do
    run_with_astrea    "${guide_file}" "${html_version}" "${ontology}" "${astrea}" "${model}"
    run_without_astrea "${guide_file}" "${html_version}" "${ontology}" "${model}"
  done
}

# ---------------------------------------------------------------------------
# Run experiments
# ---------------------------------------------------------------------------

run_all_for_version \
  "${GUIDE_V161}" \
  "1.6.1" \
  "${ONTOLOGY_V161}" \
  "${ASTREA_V161}" \
  "${GOLD_STANDARD_V161}"

run_all_for_version \
  "${GUIDE_V321}" \
  "3.2.1" \
  "${ONTOLOGY_V321}" \
  "${ASTREA_V321}" \
  "${GOLD_STANDARD_V321}"

echo
echo "================================================================"
echo "All experiments completed."
echo "Outputs written under: out/generated_shapes/"
echo "Logs written under   : out/logs/"
echo "================================================================"