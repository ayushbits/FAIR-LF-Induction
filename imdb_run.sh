# #!/bin/bash
# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/imdb/imdb_snuba_filtered \
# --dataset imdb \
# --n-classes 2 \
# --feat-model nn \
# --use_qg 1 \
# --qg_available 0 \
# --batch-size 32 \
# --lr-fnetwork 0.0003 \
# --lr-gm 0.001 \
# --prefix-mode normal \
# --metric f1 \
# --num-runs 5 \
# --num-epochs 100 \
# --save_folder /tmp \
# --loss-mask 101101 > results/imdb_snuba_filtered.txt

# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/imdb/imdb_snuba_count \
# --dataset imdb \
# --n-classes 2 \
# --feat-model nn \
# --use_qg 1 \
# --qg_available 0 \
# --batch-size 32 \
# --lr-fnetwork 0.0003 \
# --lr-gm 0.001 \
# --prefix-mode normal \
# --metric f1 \
# --num-runs 5 \
# --num-epochs 100 \
# --save_folder /tmp \
# --loss-mask 101101 > results/imdb_snuba_101101.txt


# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/imdb/classifier_filter \
# --dataset imdb \
# --n-classes 2 \
# --feat-model nn \
# --use_qg 1 \
# --qg_available 0 \
# --batch-size 32 \
# --lr-fnetwork 0.0003 \
# --lr-gm 0.001 \
# --prefix-mode normal \
# --metric f1 \
# --num-runs 5 \
# --num-epochs 100 \
# --save_folder /tmp \
# --loss-mask 101101 > results/imdb_classifier_filtered.txt

CUDA_LAUNCH_BLOCKING=0
python train_spear.py \
--seed 17 \
--data-dir reef/LFs/imdb/classifier_unfilter \
--dataset imdb \
--n-classes 2 \
--feat-model nn \
--use_qg 1 \
--qg_available 0 \
--batch-size 32 \
--lr-fnetwork 0.0003 \
--lr-gm 0.001 \
--prefix-mode normal \
--metric f1 \
--num-runs 5 \
--num-epochs 100 \
--save_folder /tmp \
--loss-mask 101101 > results/imdb_classifier_unfiltered.txt


