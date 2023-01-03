#!/bin/bash

# imdb

#  for seed in 17 22 27 32 37; do
#   logdir="imdb_snuba_count/seed${seed}"
#   python ../astra/main.py --dataset imdb --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../reef/LFs/imdb/imdb_snuba_count
#  done

# for seed in 17 22 27 32 37; do
#  logdir="normalised_imdb_snuba/seed${seed}"
#  python ../astra/main.py --dataset imdb --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../reef/LFs/imdb/normalised_snuba_imdb_filtered_16
# done

#for seed in 17 22 27 32 37; do
#  logdir="imdb_snuba_filtered_0.7_div/seed${seed}"
#  python ../astra/main.py --dataset imdb --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../reef/LFs/imdb/imdb_filtered_15_0.7
#done

# for seed in 17 22 27 32 37; do
#   logdir="grasp_IG_16_divya_2nd/seed${seed}"
#   python ../astra/main.py --dataset imdb --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/new/imdb/IG_divya_all16
# done

# for seed in 17 22 27 32 37; do
#   logdir="grasp_COV_25/seed${seed}"
#   python ../astra/main.py --dataset sms --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/new/sms/COV_25
# done

#  for seed in 17 22 27 32 37; do
#    logdir="grasp_GREEDY_normalised/seed${seed}"
#    python ../astra/main.py --dataset imdb --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/new/imdb/GREEDY_divya_normalised16
#  done

#  for seed in 17 22 27 32 37; do
#   logdir="imdb_classifier_filter_normalised/seed${seed}"
#   python ../astra/main.py --dataset imdb --logdir ${logdir} --seed $seed --learning_rate 0.0001 --hard_student_rule --datapath ../../reef/LFs/imdb/classifier_imdb_normalised
#  done