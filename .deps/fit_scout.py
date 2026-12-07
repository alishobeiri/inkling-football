"""Fit a short-horizon counterfactual outcome estimator and test ranking accuracy on unseen training branches."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('data',type=Path);p.add_argument('out',type=Path);p.add_argument('--train-through',type=int,default=149)
p.add_argument('--test-from',type=int,default=150)
args=p.parse_args()
files=[(int(path.stem.split('-')[-1]),path) for path in sorted(args.data.glob('seed-*.npz'))]
train=[(s,np.load(path)) for s,path in files if s<=args.train_through]
test=[(s,np.load(path)) for s,path in files if s>=args.test_from]
if not train or not test:raise ValueError('Both disjoint training and test seeds are required')
x=np.concatenate([data['X'] for _,data in train]);y=np.concatenate([data['y'] for _,data in train])
mirrored=x.copy();mirrored[:,[1,4,7,10,16,18,21,25,28]]*=-1
x=np.concatenate([x,mirrored]);y=np.concatenate([y,y]);del mirrored
cv2.setRNGSeed(73);cv2.setNumThreads(2)
model=cv2.ml.RTrees_create();model.setMaxDepth(12);model.setMinSampleCount(24)
model.setRegressionAccuracy(.0001);model.setActiveVarCount(20);model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,160,0))
assert model.train(x,cv2.ml.ROW_SAMPLE,y)
args.out.parent.mkdir(parents=True,exist_ok=True);model.save(str(args.out))
wins=[];gain=[];floor=[];count=0
for seed,data in test:
    pred=model.predict(data['X'])[1].ravel()
    for group in np.unique(data['groups']):
        at=data['groups']==group;true=data['y'][at];probs=pred[at];count+=1
        if np.ptp(true)<.06:continue
        wins.append(float(true[probs.argmax()]>=true.max()-.025))
        gain.append(float(true[probs.argmax()]-true.mean()))
        floor.append(float(np.mean(true>=true.max()-.025)))
result=dict(training_seeds=[s for s,_ in train],test_seeds=[s for s,_ in test],training_actions=len(y),
            unseen_positions=count,measurably_different=len(wins),near_best_fraction=float(np.mean(wins)),
            random_near_best_fraction=float(np.mean(floor)),mean_value_gain_over_random=float(np.mean(gain)))
args.out.with_suffix('.metrics.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
