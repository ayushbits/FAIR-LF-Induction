#!/bin/bash
# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/trec/trec_15_lfs_lr1 \
# --dataset trec \
# --n-classes 6 \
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
# --loss-mask 101101 > results/trec_lr_snuba_filtered.txt

# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/trec/trec_snuba_lr \
# --dataset trec \
# --n-classes 6 \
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
# --loss-mask 101101 > results/trec_lr_snuba.txt


# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/trec/val_lr_5_dict_dt1/ \
# --dataset trec \
# --n-classes 6 \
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
# --loss-mask 101101 > results/trec_lr_snuba_old.txt


CUDA_LAUNCH_BLOCKING=0
python train_spear.py \
--seed 17 \
--data-dir reef/LFs/trec/classifier_unfilter/ \
--dataset trec \
--n-classes 6 \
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
--loss-mask 101101 > results/trec_classifier_unfiltered.txt


# CUDA_LAUNCH_BLOCKING=0
# python train_spear.py \
# --seed 17 \
# --data-dir reef/LFs/trec/classifier_filter/ \
# --dataset trec \
# --n-classes 6 \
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
# --loss-mask 101101 > results/trec_classifier_filtered.txt
