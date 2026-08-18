#!/usr/bin/env bash
# Collision-solver comparison: Beauty2014, Sports2014, Toys2014, GTS and LOO splits.
#   Solvers : zcr, sequential, ingroup_pop, global_pop, random
#   5 seeds : 17, 18, 19, 20, 21
#
# All static run params (split=gts_q09_val_by_time, num_codebooks=4,
# codebook_size=256, max_epochs=300, dataloader) live in the recipe/config
# defaults and are not overridden here.


set -euo pipefail

export PYTHONPATH="./"
export SEQ_REC_DATA_PATH=/home/jovyan/shares/SR003.nfs2/recsys_data/semantic_ids

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

SEEDS=(17 18 19 20 21)

SOLVERS_GLOBAL=(global_pop random sequential zcr ingroup_pop global_pop_opt)

if [[ $1 == "Beauty2014" ]]; then
    DATASETS=(Beauty2014)
elif [[ $1 == "Sports2014" ]]; then
    DATASETS=(Sports2014)
elif [[ $1 == "Toys2014" ]]; then
    DATASETS=(Toys2014)
elif [[ $1 == "all" ]]; then
    DATASETS=(Beauty2014 Sports2014 Toys2014)
else
    echo "Wrong name of dataset"
    exit 1
fi

SPLIT=$2
# ---- GPU assignments (edit as needed) -----
GPU=0
# -------------------------------------------

SEEDS_CSV=$(IFS=,; echo "${SEEDS[*]}")

run_dataset() {
    local DATASET=$1
    local GPU=$2

    local -a COMMON=(
        recipe=GPTRec_SID
        dataset="${DATASET}"
        cuda_visible_devices="${GPU}"
        random_state="${SEEDS_CSV}"
        "dataset_params.train_dataset.shift=0"
        "dataset_params.predict_dataset.shift=0"
        split_name="${SPLIT}"
    )


    for SOLVER in "${SOLVERS_GLOBAL[@]}"; do
        echo "=== ${DATASET} | solver=${SOLVER} | split=${SPLIT} | gpu=${GPU} | seeds=${SEEDS_CSV} | extend=global | shift=0 ==="
        python runs/quantize_and_train.py --multirun \
            "${COMMON[@]}" \
            "quantization.collision_solver=${SOLVER}" \
            "quantization.extend_codebook=global"
    done
}

for DATASET in "${DATASETS[@]}"; do
    run_dataset "${DATASET}" "${GPU}"
done

wait

echo "=== All sweeps complete ==="
