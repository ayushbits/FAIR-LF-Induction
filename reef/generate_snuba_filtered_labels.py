 # python generate_filtered_labels.py sms dt 0.1 count  sms_filtered_10 15

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#get_ipython().run_line_magic('matplotlib', 'inline')
import itertools
from itertools import combinations, chain
import math
from statistics import mean
import os
import pickle
import sys
import warnings
warnings.filterwarnings("ignore")
import importlib

# In[61]:


dataset= sys.argv[1]
model = sys.argv[2]
label_percent = float(sys.argv[3])
feats = sys.argv[4]
max_lfs = int(sys.argv[6])
print('dataset is ', dataset)
loader_file = "data." + dataset+"_loader"

# dl = DataLoader()
load = importlib.import_module(loader_file)
dl = load.DataLoader()
train_primitive_matrix, val_primitive_matrix, test_primitive_matrix,train_ground, val_ground, test_ground, vizer, val_idx, common_idx, _, _, _ = dl.load_data(dataset=dataset, split_val = label_percent, feat = feats)

print('Size of validation set ', len(val_ground))
print('Size of train set ', len(train_ground))
print('Size of test set ', len(test_ground))

print('val_primitive_matrix.shape before pruning ', val_primitive_matrix.shape)

x=[vizer.get_feature_names()[val_idx[i]] for i in common_idx]

from program_synthesis.heuristic_generator import HeuristicGenerator
train_prune_feat_matrix, val_prune_feat_matrix, test_prune_feat_matrix = train_primitive_matrix[:,common_idx], val_primitive_matrix[:,common_idx], test_primitive_matrix[:,common_idx]

print('val_primitive_matrix.shape after pruning ', val_prune_feat_matrix.shape)
# hg = HeuristicGenerator(train_primitive_matrix, val_primitive_matrix, val_ground, train_ground, b=0.5)

hg = HeuristicGenerator(train_prune_feat_matrix, val_prune_feat_matrix, test_prune_feat_matrix,
                        test_ground, val_ground, train_ground, b=0.5)

hg.run_synthesizer(max_cardinality=1, idx=None, keep=3, model=model)

from program_synthesis.synthesizer import Synthesizer
syn = Synthesizer(val_prune_feat_matrix, val_ground, b=0.5)

heuristics, feature_inputs = syn.generate_heuristics('dt', 1)
print("Total Heuristics Generated: ", np.shape(heuristics)[1])


optimal_betas = syn.find_optimal_beta(heuristics[0], val_prune_feat_matrix, feature_inputs[0], val_ground)
print(len(optimal_betas))



def apply_heuristics(heuristics, primitive_matrix, feat_combos, beta_opt):
        """ 
        Apply given heuristics to given feature matrix X and abstain by beta

        heuristics: list of pre-trained logistic regression models
        feat_combos: primitive indices to apply heuristics to
        beta: best beta value for associated heuristics
        """

        def marginals_to_labels(hf,X,beta):
            marginals = hf.predict_proba(X)[:,1]
            labels_cutoff = np.zeros(np.shape(marginals))
            labels_cutoff[marginals <= (0.5-beta)] = -1.
            labels_cutoff[marginals >= (0.5+beta)] = 1.
            return labels_cutoff

        L = np.zeros((np.shape(primitive_matrix)[0],len(heuristics)))
        for i,hf in enumerate(heuristics):
            L[:,i] = marginals_to_labels(hf,primitive_matrix[:,feat_combos[i]],beta_opt[i])
        return L


val_labels=apply_heuristics(heuristics[0], val_prune_feat_matrix, feature_inputs[0], optimal_betas)
train_labels=apply_heuristics(heuristics[0], train_prune_feat_matrix, feature_inputs[0], optimal_betas)
test_labels=apply_heuristics(heuristics[0], test_prune_feat_matrix, feature_inputs[0], optimal_betas)

df1=pd.DataFrame(train_labels)

df3=pd.DataFrame(val_labels)

df2=df1.copy()
df4=df3.copy()


accuracy=[]
for i in range(val_labels.shape[1]):
    correct_label=0
    total_labeled=0
    for j in range(val_labels.shape[0]):
        if val_labels[j][i]==val_ground[j]:
            correct_label+=1
            total_labeled+=1
        elif val_labels[j][i]!=0:
            total_labeled+=1
    if total_labeled>0:
        accuracy.append(correct_label/total_labeled)
    else:
        accuracy.append(0)


print(len(accuracy))


index=list([i for i in range(df2.shape[1])])
#print(index)
coverage_indi=[]
for j in list(itertools.combinations(index,1)):
    a=list(j)
    #print(a)
    sum1=0
    total = df2[a].sum(axis=1)
    #print(total[10])
    for i in total:
        if i!=0:
            sum1 = sum1+1
    coverage_indi.append(sum1)
#print(coverage_indi)


def findworth(score,idxs,w):
    accuracy=0
    comb_v=[]
    for i in idxs:
        comb_v.append(score[i])
    accuracy=mean(comb_v)
    total=df2[idxs].sum(axis=1)
    #print(total.shape)
    total1=df4[idxs].sum(axis=1)
    cov_unlabel=0
    cov_label=0
    for i in list(total):
        if i!=0:
            cov_unlabel+=1
    for j in list(total1):
        if j!=0:
            cov_label+=1
        
    worth=w*accuracy+(1-w)*(cov_unlabel/len(train_ground)) 
    return worth , cov_unlabel/len(train_ground), cov_label/len(val_ground), accuracy   #returns the objective list a



per_player=[]
for i in range(len(accuracy)):
    per_player.append(accuracy[i]+coverage_indi[i])
best_player=per_player.index(max(per_player))
print(best_player)


pre_set=list([best_player])

def next_best(previous_set,w):
    contri_list=[]
    player_list=[]
    players=[i for i in range(len(accuracy))]
    #print(players)
    for player in players:
        if player not in previous_set:
        #print(player)
            contri=0
            b=[]
            b=previous_set.copy()
            b.append(player)
            b.sort()
            #print(b)
            contri=contri+(findworth(accuracy,b,w)[0]-findworth(accuracy,previous_set,w)[0])
            #print(contri)
            #print(findworth(v,previous_set)[0])
            player_list.append(player)
            contri_list.append(contri)
    best_contri=player_list[contri_list.index(max(contri_list))]
    return best_contri


next_best(pre_set,0.5)

def best_sequence(previous_set,w):
    c=previous_set.copy()
    while findworth(accuracy,previous_set,w)[2]<1.0 and len(previous_set)< max_lfs:
        # print("The coverage on labeled set is", findworth(accuracy,previous_set,w)[2])
        previous_set.append(next_best(c,w))
        c.append(next_best(c,w))
        c.sort()
        # print("The average accuracy till now",findworth(accuracy,previous_set,w)[3],"\nBest set till now",previous_set)
    print("\n======================================================================================\nThe final best is",previous_set,"\nThe final average accuracy is",findworth(accuracy,previous_set,w)[3],"\nThe final coverage was",findworth(accuracy,previous_set,w)[1]*100, '% datapoints.',"\nTotal lfs are ",len(previous_set) )
    print("The coverage on labeled set is", findworth(accuracy,previous_set,w)[2])
    return previous_set



pre_set=list([best_player])
best_set=best_sequence(pre_set,0.5)
total=df2[best_set].sum(axis=1)

labels=[]
for i in total:
    if i>0:
        labels.append(1)
    elif i<0:
        labels.append(-1)
    else:
        labels.append(0)

correct_labeled=0
total_labeled=0
for i in range(len(train_ground)):
    if labels[i]==train_ground[i]:
        correct_labeled += 1
    else:
        pass
    if labels[i]!=0:
        total_labeled+=1
    else:
        pass
accur=correct_labeled/total_labeled
print("Accuracy on training set",accur,"\nCoverage on the training set",total_labeled/len(train_ground))

df6=df2[best_set]

conflict=0
for i in range(df6.shape[0]):
    total=0
    total_posi=0
    total_nega=0
    label=df6.iloc[i]
    for j in label:
        if j==1:
            total+=1
            total_posi+=1
        elif j==-1:
            total+=1
            total_nega+=1
    if total_posi>0 and total_nega>0:
        conflict+=1
        #print(conflict, total_posi, total, total_nega)
conflict_rate=conflict/df6.shape[0]
print("The conflict rate is",conflict_rate)

features=[x[i] for i in best_set]
print(features)
num_classes = len(np.unique(train_ground))
my_labels=val_labels[:,best_set]
val_labels.shape[1]

el = list(range(1,num_classes))
el.append(-1)
labels_lfs = []
idxs = []
for i in range(my_labels.shape[1]):
    for j in el:
        #print(np.where(my_labels.T[i]==j)[0])
        if len(np.where(my_labels.T[i]==j)[0]) > 1:
            labels_lfs.append(j)
            idxs.append(i)
            break;



lx = np.asarray(labels_lfs) #pahle me tha
print('LFS are ', lx)
lx = [0 if x == -1 else x for x in lx]

# zipped = list(zip(features, lx))

# df = pd.DataFrame(zipped, columns=['Feature', 'Class'])

save_dir=sys.argv[5] #'sms_val_20_2.5_sup5_dt1'
mode='normal'


save_path = "LFs/"+ dataset + "/" + save_dir
os.makedirs(save_path, exist_ok=True) 
# save_path = "generated_data/" + dataset #+ "/" + mode
print('save_path', save_path)
val_file_name = mode + '_val_LFs.npy'
train_file_name = mode + '_train_LFs.npy'
test_file_name = mode + '_test_LFs.npy'
heuristics_snuba=mode+'_heuristics_snuba.npy'


np.save(os.path.join(save_path ,val_file_name), val_labels[:,best_set])
np.save(os.path.join(save_path ,train_file_name), train_labels[:,best_set])
np.save(os.path.join(save_path ,test_file_name), test_labels[:,best_set])
print('labels saved')


trx =  train_labels[:,best_set] # np.load(os.path.join(save_path ,train_file_name))
valx = val_labels[:,best_set]# np.load(os.path.join(save_path ,val_file_name))
testx = test_labels[:,best_set] #np.load(os.path.join(save_path ,test_file_name))


train_primitive_matrix, val_primitive_matrix, test_primitive_matrix = dl.load_data(dataset=dataset, split_val = 0.1, feat = 'all-features') # Getting Lemmatized features here

print('val_features without any filter/pruning ', val_primitive_matrix.shape)
upto = int(len(val_ground)/2 ) 

d_L, U_L = val_ground[:upto], train_ground
d_x, U_x = val_primitive_matrix[:upto], train_primitive_matrix #features
d_l, U_l = valx[:upto,:], trx #LFs

file_name = mode + '_k.npy'
np.save(os.path.join(save_path , file_name), lx)


def lsnork_to_l_m(lsnork, num_classes):
	m = 1 - np.equal(lsnork, -1).astype(int)
	l = m*lsnork + (1-m)*num_classes
	return l,m


d_d = np.array([1.0] * len(d_x))
d_r = np.zeros(d_l.shape) #rule exemplar coupling unavailable
d_L[np.where(d_L==-1)[0]] = 0

d_l[np.where(d_l==-1)]=10
d_l[np.where(d_l==0)]=-1
d_l[np.where(d_l==10)]=0
d_l, d_m = lsnork_to_l_m(d_l, num_classes)

pickle_save = "LFs/"+ dataset + "/" + save_dir


# In[115]:


file_name = mode + '_d_processed.p'
with open(os.path.join(pickle_save, file_name),"wb") as f:
    pickle.dump(d_x,f)
    pickle.dump(d_l,f)
    pickle.dump(d_m,f)
    pickle.dump(d_L,f)
    pickle.dump(d_d,f)
    pickle.dump(d_r,f)


# In[116]:


U_d = np.array([1.0] * len(U_x))
U_r = np.zeros(U_l.shape) #rule exemplar coupling unavailable

U_L[np.where(U_L==-1)[0]] = 0

U_l[np.where(U_l==-1)]=10
U_l[np.where(U_l==0)]=-1
U_l[np.where(U_l==10)]=0
U_l, U_m = lsnork_to_l_m(U_l, num_classes)
# U_L[np.where(U_L==-1)[0]] = 0

file_name = mode + '_U_processed.p'
with open(os.path.join(pickle_save, file_name),"wb") as f:
    pickle.dump(U_x,f)
    pickle.dump(U_l,f)
    pickle.dump(U_m,f)
    pickle.dump(U_L,f)
    pickle.dump(U_d,f)
    pickle.dump(U_r,f)


# In[117]:


val_L = val_ground[upto:]
val_x = val_primitive_matrix[upto:] #features
val_l = valx[upto:,:] #L
val_d = np.array([1.0] * len(val_x))
val_r = np.zeros(val_l.shape) #rule exemplar coupling unavailable
val_L[np.where(val_L==-1)[0]] = 0

val_l[np.where(val_l==-1)]=10
val_l[np.where(val_l==0)]=-1
val_l[np.where(val_l==10)]=0
val_l, val_m = lsnork_to_l_m(val_l, num_classes)
file_name = mode + '_validation_processed.p'
with open(os.path.join(pickle_save,file_name),"wb") as f:
    pickle.dump(val_x,f)
    pickle.dump(val_l,f)
    pickle.dump(val_m,f)
    pickle.dump(val_L,f)
    pickle.dump(val_d,f)
    pickle.dump(val_r,f)
    
# In[33]:


test_L = test_ground
test_x = test_primitive_matrix #features
test_l = testx.copy() #L
test_d = np.array([1.0] * len(test_x))
test_r = np.zeros(test_l.shape) #rule exemplar coupling unavailable
test_L[np.where(test_L==-1)[0]] = 0

test_l[np.where(test_l==-1)]=10
test_l[np.where(test_l==0)]=-1
test_l[np.where(test_l==10)]=0

test_l, test_m = lsnork_to_l_m(test_l, num_classes)
file_name = mode + '_test_processed.p'

with open(os.path.join(pickle_save,file_name),"wb") as f:
    pickle.dump(test_x,f)
    pickle.dump(test_l,f)
    pickle.dump(test_m,f)
    pickle.dump(test_L,f)
    pickle.dump(test_d,f)
    pickle.dump(test_r,f)


print('Final Size of d set , U set  , validation set , test set', len(d_L), len(U_L), len(val_L), len(test_L))



with open (os.path.join(pickle_save, 'generatedLFs.txt'), 'w') as f:
    for j, i in zip(features, lx):
        f.write(str(j) + ',' + str(i) + '\n')