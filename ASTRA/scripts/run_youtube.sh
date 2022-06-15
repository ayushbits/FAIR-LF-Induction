#!/bin/bash


# YOUTUBE
# for seed in 17 22 27 32 37; do
#   logdir="youtube_snuba_count/seed${seed}"
#   python ../astra/main.py --dataset youtube --logdir ${logdir} --seed $seed --learning_rate 0.0001 --hard_student_rule --datapath ../../reef/LFs/youtube/youtube_snuba_count
# done

# for seed in 17 22 27 32 37; do
#   logdir="youtube_snuba_filtered/seed${seed}"
#   python ../astra/main.py --dataset youtube --logdir ${logdir} --seed $seed --learning_rate 0.0001 --hard_student_rule --datapath ../../reef/LFs/youtube/youtube_snuba_filtered
# done

for seed in 17 22 27 32 37; do
  logdir="grasp_IG_7/seed${seed}"
  python ../astra/main.py --dataset youtube --logdir ${logdir} --seed $seed --learning_rate 0.0001 --hard_student_rule --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/youtube/IG_7
done

for seed in 17 22 27 32 37; do
  logdir="grasp_cov_7/seed${seed}"
  python ../astra/main.py --dataset youtube --logdir ${logdir} --seed $seed --learning_rate 0.0001 --hard_student_rule --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/youtube/COV_7
done

for seed in 17 22 27 32 37; do
  logdir="grasp_greedy_7/seed${seed}"
  python ../astra/main.py --dataset youtube --logdir ${logdir} --seed $seed --learning_rate 0.0001 --hard_student_rule --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/youtube/GREEDY_7
done




