# Train SPEAR Model
bash imdb_run.sh

Generate LFs inside reef/
## Generate SNUBA Labels
`python generate_snuba_labels.py sst5 normal dt 1 26 sst5_snuba_count count`

## Generate SNUBA Filtered Labels
`python generate_snuba_filtered_labels.py sms dt 0.1 count sms_snuba_filtered 40`

## Generate CLassifier Weighted LFS
`python classifier_weights.py --n-classes 2 --feats count --max-final-lfs 20 --num-rules 40 --data-dir classifier-filtered --filter 1 --dataset imdb`


- Greedy Fitlering
`greedy_filtering.py
from greedy_filtering import greedy`

Look at classifier_weights.py
