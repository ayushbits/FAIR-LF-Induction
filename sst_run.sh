#!/bin/bash

# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/sst5/sst5_snuba_filtered \
# --dataset sst5 \
# --n-classes 5 \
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
# --loss-mask 101101 > results/sst5_snuba_filtered.txt


# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/sst5/sst5_snuba_filtered_60 \
# --dataset sst5 \
# --n-classes 5 \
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
# --loss-mask 101101 > results/sst5_snuba_filtered_60.txt


# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/sst5/sst5_snuba_filtered_70 \
# --dataset sst5 \
# --n-classes 5 \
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
# --loss-mask 101101 > results/sst5_snuba_filtered_70.txt



# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/sst5/sst5_snuba_count \
# --dataset sst5 \
# --n-classes 5 \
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
# --loss-mask 101101 > results/sst5_snuba.txt


# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/sst5/classifier_filter \
# --dataset sst5 \
# --n-classes 5 \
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
# --loss-mask 101101 > results/sst5_classifier_filtered.txt


CUDA_VISIBLE_DEVICES=1,2
python train_spear.py \
--seed 17 \
--data-dir reef/LFs/sst5/classifier_unfilter \
--dataset sst5 \
--n-classes 5 \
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
--loss-mask 101101 > results/sst5_classifier_unfiltered.txt
