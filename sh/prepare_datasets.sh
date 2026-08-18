#!/usr/bin/env bash
# Prepare Beauty2014, Sports2014, and Toys2014 for the collision-solver comparison.
#
# Run from the project root:
#   bash sh/prepare_datasets_gts.sh
#
# What this script does:
#   Step 0 - Download the Amazon 2014 ratings and metadata from SNAP.
#   Step 1 - Preprocess (5-core filtering, consecutive-duplicate removal).
#   Step 2 - Create global temporal splits (gts_q09_val_by_time).
#   Step 3 - Generate all-MiniLM-L6-v2 embeddings for all three datasets.
#
# GPU for embedding generation is controlled by EMBED_GPU (default 0).
# No GPU is needed for steps 0-2.

set -euo pipefail

export PYTHONPATH="./"
export CLEARML_SUPPRESS_UPDATE_MESSAGE=1
export SEQ_REC_DATA_PATH=${SEQ_REC_DATA_PATH:?Set SEQ_REC_DATA_PATH to the directory where datasets should be stored}

EMBED_GPU=${EMBED_GPU:-0}

DATASETS=(Beauty2014 Sports2014 Toys2014)

---------------------------------------------------------------------------
Step 0 — raw data: interactions CSVs + SNAP metadata
---------------------------------------------------------------------------
echo "=== Step 0: Setting up raw data ==="
python runs/get_data/setup_amazon2014.py


---------------------------------------------------------------------------
Step 1 — preprocess (5-core filtering)
---------------------------------------------------------------------------
echo "=== Step 1: Preprocessing ==="

for DATASET in "${DATASETS[@]}"; do
    echo "--- Preprocessing ${DATASET} ---"
    python runs/preprocess.py \
        dataset="${DATASET}" \
        "preprocessing_params.n_core_filtering=True" \
        "preprocessing_params.rm_consecutive_dups=True" \
        "preprocessing_params.item_min_count=5" \
        "preprocessing_params.user_min_count=5"
done

---------------------------------------------------------------------------
Step 3 — LOO splits
---------------------------------------------------------------------------
echo "=== Step 3: Creating LOO splits ==="

for DATASET in "${DATASETS[@]}"; do
    echo "--- Splitting ${DATASET} ---"
    python runs/split.py \
        dataset="${DATASET}" \
        splitting_strategy=loo \
        split_name=leave_one_out
done


---------------------------------------------------------------------------
Step 4 — GTS splits
---------------------------------------------------------------------------

echo "=== Step 4: Creating GTS splits ==="

for DATASET in "${DATASETS[@]}"; do
    echo "--- Splitting ${DATASET} ---"
    python runs/split.py \
        dataset="${DATASET}" \
        splitting_strategy=gts \
        splitting_strategy.time_threshold=0.9 \
        splitting_strategy.val_type=by_time \
        splitting_strategy.val_time_threshold=0.9 \
        split_name=gts_q09_val_by_time
done


echo "=== Step 4: Generating all-MiniLM-L6-v2 embeddings (GPU ${EMBED_GPU}) ==="

for DATASET in "${DATASETS[@]}"; do
    echo "--- Generating embeddings for ${DATASET} (LOO) ---"
    python runs/build_semantic_embeddings.py \
        dataset="${DATASET}" \
        name=all-MiniLM-L6-v2 \
        split_name=leave_one_out \
        cuda_visible_devices="${EMBED_GPU}"
done


for DATASET in "${DATASETS[@]}"; do
    echo "--- Generating embeddings for ${DATASET} (LOO) ---"
    python runs/build_semantic_embeddings.py \
        dataset="${DATASET}" \
        name=all-MiniLM-L6-v2 \
        split_name=gts_q09_val_by_time \
        cuda_visible_devices="${EMBED_GPU}"
done

echo "=== All dataset preparation complete ==="
