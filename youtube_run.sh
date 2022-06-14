#!/bin/bash
# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/youtube/youtube_snuba_filtered \
# --dataset youtube \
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
# --loss-mask 101101 > results/youtube_filtered_snuba_101101.txt

# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/youtube/youtube_snuba_count \
# --dataset youtube \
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
# --loss-mask 101101 > results/youtube_snuba_101101.txt


CUDA_LAUNCH_BLOCKING=0
python train_spear.py \
--seed 17 \
--data-dir reef/LFs/youtube/classifier_unfilter \
--dataset youtube \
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
--loss-mask 101101 > results/classifier_unfiltered.txt


# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/youtube/classifier_filter \
# --dataset youtube \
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
# --loss-mask 101101 > results/classifier_filtered.txt