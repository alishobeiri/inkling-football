"""Learn ball-interception directions from historical development traces, split by match seed."""
import argparse,hashlib,json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from pitch_prediction import features,baseline_target,outcome_target
from tactical_context import KEYS
from match_store import load_match
FLIP={'6':'6','3':'9','2':'8','1':'7','4':'4','7':'1','8':'2','9':'3','5':'5'}
p=argparse.ArgumentParser();p.add_argument('out',type=Path);args=p.parse_args()
base=ROOT/'runs/reliability'
training=[];targets=[];test=[];truth=[];bench=[];seen=set()
paths=[f for name in ('v03','v05','v09','v10','v12','v13','v17','v23','v26','v30') for f in sorted((base/name).glob('match-*.json'))]
for path in paths:
    g=load_match(path);seed=g['seed'];rows=g['decisions']
    for i in range(0,len(rows)-2,3):
        s=rows[i]['state']
        if s['mode']!='normal' or s['possession'][0]==0:continue
        x=features(s);k=outcome_target(rows,i)
        if k is None or k not in KEYS:continue
        ident=(seed,rows[i]['frame'],tuple(x),k)
        if ident in seen:continue
        seen.add(ident)
        if seed<62:
            training.extend((x,features(s,-1)));targets.extend((KEYS.index(k),KEYS.index(FLIP[k])))
        else:
            test.append(x);truth.append(KEYS.index(k));bench.append(baseline_target(s))
X=np.array(training,dtype=np.float32);Y=np.array(targets,dtype=np.int32)
del training,targets,seen
cv2.setRNGSeed(28);cv2.setNumThreads(2)
m=cv2.ml.RTrees_create();m.setMaxDepth(20);m.setMinSampleCount(14);m.setActiveVarCount(22);m.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,100,0))
assert m.train(X,cv2.ml.ROW_SAMPLE,Y)
args.out.parent.mkdir(parents=True,exist_ok=True);m.save(str(args.out))
pred=m.predict(np.array(test,dtype=np.float32))[1].ravel().astype(int);truth=np.array(truth)
baseline=np.array([KEYS.find(k) for k in bench]);diff=pred!=baseline
stats=dict(train_count=len(Y),test_count=len(truth),training_seeds='42-61',test_seeds='62-69',source_candidates=sorted(set(f.parent.name for f in paths)),baseline_accuracy=float(np.mean(baseline==truth)),forecast_accuracy=float(np.mean(pred==truth)),differences=int(sum(diff)),accuracy_on_differences=float(np.mean(pred[diff]==truth[diff])),baseline_on_differences=float(np.mean(baseline[diff]==truth[diff])))
args.out.with_suffix('.metrics.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats)
