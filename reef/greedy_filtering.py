## Assuming Abstain Class is -1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
from itertools import combinations, chain
import math
from statistics import mean
import os
import pickle

import warnings
warnings.filterwarnings("ignore")


def greedy(train_metric, val_metric, val_ground, max_lfs = 28, w=0.5):
    '''
    input:
        train_metric : num_instance x num_LFs matrix
        val_metric : num_instance x num_LFs matrix
        val_ground : gold labels on validation set
        max_lfs : maximum number of LFs to return as subset 

    return : dictionary where key correspond to index of train_L and value is the corresponding label assigned by LF

    Stopping condition is either coverage on labeled set is 100%  or max_lfs gets exhausted.
    ABSTAIN should be equal to 0.
    '''
    len_train_ground = train_metric.shape[0]
    df2=pd.DataFrame(train_metric)
    df4=pd.DataFrame(val_metric)
    accuracy=[]
    for i in range(val_metric.shape[1]):
        correct_label=0
        total_labeled=0
        for j in range(val_metric.shape[0]):
            if val_metric[j][i]==val_ground[j]:
                correct_label+=1
                total_labeled+=1
            elif val_metric[j][i]!=0:
                total_labeled+=1
        if total_labeled>0:
            accuracy.append(correct_label/total_labeled)
        else:
            accuracy.append(0)
    index=list([i for i in range(df2.shape[1])])

    coverage_indi=[]
    for j in list(itertools.combinations(index,1)):
        a=list(j)
        sum1=0
        total = df2[a].sum(axis=1)
        for i in total:
            if i!=0:
                sum1 = sum1+1
        coverage_indi.append(sum1)

    def findworth(score,idxs,w):
        accurac=0
        comb_v=[]
        for i in idxs:
            comb_v.append(score[i])
        accurac=mean(comb_v)
        total=df2[idxs].sum(axis=1)
        total1=df4[idxs].sum(axis=1)
        cov_unlabel=0
        cov_label=0
        for i in list(total):
            if i!=0:
                cov_unlabel+=1
        for j in list(total1):
            if j!=0:
                cov_label+=1
        
        worth=w*accurac+(1-w)*(cov_unlabel/len_train_ground)
        return worth , cov_unlabel/len_train_ground, cov_label/len(val_ground), accurac
        
    per_player=[]
    for i in range(len(accuracy)):
        per_player.append(accuracy[i]+coverage_indi[i])
    best_player=per_player.index(max(per_player))
    print("Best player in first iteration is",best_player)
    pre_set=list([best_player])
    
    
    def next_best(previous_set,w):
        contri_list=[]
        player_list=[]
        players=[i for i in range(len(accuracy))]
        for player in players:
            if player not in previous_set:
                contri=0
                b=[]
                b=previous_set.copy()
                b.append(player)
                b.sort()
                contri=contri+(findworth(accuracy,b,w)[0]-findworth(accuracy,previous_set,w)[0])
                player_list.append(player)
                contri_list.append(contri)
        best_contri=player_list[contri_list.index(max(contri_list))]
        return best_contri
    
    def best_sequence(previous_set,w):
        c=previous_set.copy()
        print('max lfs are ', max_lfs)
        print('len(previous_set) ', len(previous_set))
        print(findworth(accuracy,previous_set,w)[2], ' findworth(accuracy,previous_set,w)[2]')
        while findworth(accuracy,previous_set,w)[2] < 1.0 and len(previous_set) < max_lfs:
            print("The coverage on labeled set is", findworth(accuracy,previous_set,w)[2])
            previous_set.append(next_best(c,w))
            c.append(next_best(c,w))
            c.sort()
            print("The average accuracy till now",findworth(accuracy,previous_set,w)[3],"\nBest set till now",previous_set)
        print("======================================================================================")
        print(" The final best is", previous_set)
        print(" The final average accuracy is",findworth(accuracy,previous_set,w)[3])
        print("The final coverage was",findworth(accuracy,previous_set,w)[1]*100, ' datapoints.')
        print("Total lfs are ",len(previous_set) )
        return previous_set
    
    best_set = best_sequence(pre_set, w)
    df6=df2[best_set]
    
    num_classes = len(np.unique(val_ground))
    
    my_labels=val_metric[:,best_set]
    
    el = list(range(1,num_classes))
    el.append(-1)
    labels_lfs = []
    for i in range(my_labels.shape[1]):
        for j in el:
            if len(np.where(my_labels.T[i]==j)[0]) > 0:
                labels_lfs.append(j)
                break

    print("The best set is", best_set ,"\n Classes of Lfs are", labels_lfs)
    print('len(final_set) ', len(best_set))
    print('len (labels_lfs)', len(labels_lfs))
    final = {}

    assert len(best_set) == len(labels_lfs)
    labels_lfs = [0 if x == -1 else x for x in labels_lfs]
    for i, j in zip(best_set, labels_lfs):
        final[i] = j
    return final


