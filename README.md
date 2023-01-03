Generate LFs inside reef/
## Generate SNUBA LFS
`python generate_snuba_labels.py imdb normal dt 1 26 imdb_snuba_count count`

## Generate SNUBA Graph-Cut filtered LFS
`python generate_snuba_filtered_labels_graphcut.py imdb dt 0.1 count imdb_snuba_filtered 15`

## Generate Classifier Weighted filtered GraphCut LFS
`python classifier_weights.py --n-classes 2 --feats count --max-final-lfs 15 --num-rules 50 --data-dir classifier-filtered --filter 1 --dataset imdb`

## Train Spear
bash run_imdb.sh

## Train ASTRA



- Greedy Fitlering
`greedy_filtering.py
from greedy_filtering import greedy`

Look at classifier_weights.py
