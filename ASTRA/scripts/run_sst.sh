#!/bin/bash

# # SST
 #for seed in 17 22 27 32 37; do
 #  logdir="SST_snuba_count/seed${seed}"
 #  python ../astra/main.py --dataset sst5 --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../reef/LFs/sst5/sst5_snuba_count
 #done

# SST
for seed in 17 22 27 32 37; do
  logdir="SST_snuba_filtered_graph_cut/seed${seed}"
  python ../astra/main.py --dataset sst5 --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../reef/LFs/sst5/sst_filtered_70_graph_cut_corr
done
# SST
#for seed in 17 22 27 32 37; do
#  logdir="SST_IG_15_divya_/seed${seed}"
#  python ../astra/main.py --dataset sst5 --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/new/sst5/IG_divya_all70
#done

#SST
#for seed in 17 22 27 32 37; do
#  logdir="SST_COV_15/seed${seed}"
#  python ../astra/main.py --dataset sst5 --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/sst5/COV_15
#done

# SST
# for seed in 17 22 27 32 37; do
#  logdir="SST_GREEDY_70_graph_cut/seed${seed}"
#  python ../astra/main.py --dataset sst5 --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/new/sst5/GREEDY_divya_graph_cut70
# done

# SST
# for seed in 17 22 27 32 37; do
#   logdir="SST_classifier_filter_graph_cut/seed${seed}"
#   python ../astra/main.py --dataset sst5 --logdir ${logdir} --seed $seed --learning_rate 0.0001 --finetuning_rate 0.0001 --datapath  ../../reef/LFs/sst5/classifier_sst_graph_cut
# done