#!/bin/bash
# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/sms/sms_snuba_filtered \
# --dataset sms \
# --n-classes 2 \
# --feat-model nn \
# --use_qg 1 \
# --qg_available 0 \
# --batch-size 256 \
# --lr-fnetwork 0.0001 \
# --lr-gm 0.01 \
# --prefix-mode normal \
# --metric f1 \
# --num-runs 5 \
# --num-epochs 100 \
# --save_folder /tmp \
# --loss-mask 101101 > results/sms_snuba_filtered_101101.txt

# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/sms/sms_snuba_count \
# --dataset sms \
# --n-classes 2 \
# --feat-model nn \
# --use_qg 1 \
# --qg_available 0 \
# --batch-size 256 \
# --lr-fnetwork 0.0001 \
# --lr-gm 0.01 \
# --prefix-mode normal \
# --metric f1 \
# --num-runs 5 \
# --num-epochs 100 \
# --save_folder /tmp \
# --loss-mask 101101 > results/sms_snuba_101101.txt

# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/sms/classifier_filter \
# --dataset sms \
# --n-classes 2 \
# --feat-model nn \
# --use_qg 1 \
# --qg_available 0 \
# --batch-size 256 \
# --lr-fnetwork 0.0001 \
# --lr-gm 0.01 \
# --prefix-mode normal \
# --metric f1 \
# --num-runs 5 \
# --num-epochs 100 \
# --save_folder /tmp \
# --loss-mask 101101 > results/sms_classifier_filtered.txt

CUDA_LAUNCH_BLOCKING=0
python train_spear.py \
--seed 17 \
--data-dir reef/LFs/sms/classifier_unfilter \
--dataset sms \
--n-classes 2 \
--feat-model nn \
--use_qg 1 \
--qg_available 0 \
--batch-size 256 \
--lr-fnetwork 0.0001 \
--lr-gm 0.01 \
--prefix-mode normal \
--metric f1 \
--num-runs 5 \
--num-epochs 100 \
--save_folder /tmp \
--loss-mask 101101 > results/sms_classifier_unfiltered.txt