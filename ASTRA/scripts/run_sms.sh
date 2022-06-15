#!/bin/bash

# SMS

# for seed in 17 22 27 32 37; do
#   logdir="sms_snuba_count/seed${seed}"
#   python ../astra/main.py --dataset sms --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../reef/LFs/sms/sms_snuba_count
# done

# for seed in 17 22 27 32 37; do
#   logdir="sms_snuba_filtered/seed${seed}"
#   python ../astra/main.py --dataset sms --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../reef/LFs/sms/sms_snuba_filtered
# done

for seed in 17 22 27 32 37; do
  logdir="grasp_IG_18/seed${seed}"
  python ../astra/main.py --dataset sms --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/sms/IG_18
done

for seed in 17 22 27 32 37; do
  logdir="grasp_COV_18/seed${seed}"
  python ../astra/main.py --dataset sms --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/sms/COV_18
done

for seed in 17 22 27 32 37; do
  logdir="grasp_GREEDY_18/seed${seed}"
  python ../astra/main.py --dataset sms --logdir ${logdir} --seed $seed --learning_rate 0.0001 --datapath ../../../exp-Learning-From-Rules/spear/notebooks/YOUTUBE/data_processed/sms/GREEDY_18
done