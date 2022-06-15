#!/bin/bash

# # TREC
# for seed in 17 22 27 32 37; do
#   logdir="trec_snuba_filtered/seed${seed}"
#   python ../astra/main.py --dataset trec --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../reef/LFs/trec/trec_15_lfs_lr1
# done


# # TREC
# for seed in 17 22 27 32 37; do
#   logdir="trec_IG_15/seed${seed}"
#   python ../astra/main.py --dataset trec --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/trec/IG_15
# done

# TREC
for seed in 17 22 27 32 37; do
  logdir="trec_COV_15/seed${seed}"
  python ../astra/main.py --dataset trec --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/trec/COV_15
done

# TREC
for seed in 17 22 27 32 37; do
  logdir="trec_GREEDY_15/seed${seed}"
  python ../astra/main.py --dataset trec --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/trec/GREEDY_15
done