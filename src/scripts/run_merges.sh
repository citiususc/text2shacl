#!/usr/bin/env bash
# run_merges.sh
#
# Run all SHACL merges (priority-llm and restrictive) for both guide versions.
# merge_shacl_shapes.py writes output directly to out/integrations/{technique}/
# so no post-move step is needed.
#
# Usage:
#   ./src/scripts/run_merges.sh               (from anywhere)

set -euo pipefail

# ---------------------------------------------------------------------------
# Anchor all paths to the project root regardless of where the script is run
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MERGE_SCRIPT="$PROJECT_ROOT/src/scripts/merge_shacl_shapes.py"

OLD_OUTPUT_DIR="$PROJECT_ROOT/out/generated_shapes/rinf-application-guide-v1-6-1-from-pdf"
NEW_OUTPUT_DIR="$PROJECT_ROOT/out/generated_shapes/rinf-application-guide-v3-2-1"
OLD_ASTREA="$PROJECT_ROOT/resources/knowledge/previous_version/astrea-shapes.ttl"
NEW_ASTREA="$PROJECT_ROOT/resources/knowledge/astrea-shapes.ttl"

# ---------------------------------------------------------------------------
# merge_shacl_shapes.py writes directly to out/integrations/{technique}/
# so we only need to ensure the directories exist as a safety measure.
# ---------------------------------------------------------------------------
mkdir -p \
    "$PROJECT_ROOT/out/integrations/priority-llm" \
    "$PROJECT_ROOT/out/integrations/restrictive"

run_merges_for_dir() {
    local output_dir="$1"
    local astrea_file="$2"

    echo "============================================================"
    echo "Processing directory: $output_dir"
    echo "Using Astrea baseline: $astrea_file"
    echo "============================================================"

    shopt -s nullglob
    for generated_file in "$output_dir"/*.ttl; do
        echo
        echo "------------------------------------------------------------"
        echo "Generated file: $generated_file"
        echo "------------------------------------------------------------"

        echo "[1/2] Running priority-llm merge..."
        python3 "$MERGE_SCRIPT" "$astrea_file" "$generated_file" --technique priority-llm

        echo "[2/2] Running restrictive merge..."
        python3 "$MERGE_SCRIPT" "$astrea_file" "$generated_file" --technique restrictive
    done
    shopt -u nullglob
}

run_merges_for_dir "$OLD_OUTPUT_DIR" "$OLD_ASTREA"
run_merges_for_dir "$NEW_OUTPUT_DIR" "$NEW_ASTREA"

echo
echo "============================================================"
echo "All merges completed successfully."
echo "Priority outputs:    $PROJECT_ROOT/out/integrations/priority-llm"
echo "Restrictive outputs: $PROJECT_ROOT/out/integrations/restrictive"
echo "============================================================"