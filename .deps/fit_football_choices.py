"""Fit small field descriptions within unordered action pairs using recorded teacher buttons."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from choice_context import TACTICS,description
from demonstration_scout import weights
from learn_demonstration_context import describe
from match_store import save
from player_context import ACTION_KEYS,system_prompt

RUN=ROOT/"runs/tinker-imitation"
OUT=RUN/"unordered-corrected"
SPLIT=json.loads((ROOT/"runs/training-reference/tamakeri-medium/imitation-split.json").read_text())


def data(paths,params):
    arrays=[];targets=[]
    for path in paths:
        with np.load(path) as a:
            arrays.append(a["x"]);targets.append(a["y"]);names=a["fields"].tolist()
    x=np.concatenate(arrays);y=np.concatenate(targets)
    z=np.clip((x-params["mean"])/params["scale"],-8,8)
    for i in range(3):z=np.maximum(z@params[f"w{i}"]+params[f"b{i}"],0)
    pred=z@params["w3"]+params["b3"]
    pairs=np.sort(np.argsort(-pred,axis=1)[:,:2],axis=1)
    return x,y,np.array([ACTION_KEYS[a]+ACTION_KEYS[b] for a,b in pairs]),names


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    scout=json.loads((RUN/"scout-corrected/features.json").read_text())["demonstration_scout"]
    params=weights(scout["path"],scout["sha256"])
    train=[RUN/"observations"/f"seed-{s}.npz" for s in SPLIT["training"]]
    train+=sorted((RUN/"corrections").glob("seed-*.npz"))
    assert len(train)==40
    x,y,pairs,names=data(train,params)
    xv,yv,pairsv,_=data([RUN/"observations"/f"seed-{s}.npz" for s in SPLIT["validation"]],params)
    trees={};train_counts=defaultdict(Counter);valid_counts=defaultdict(Counter)
    binary=np.all((x==0)|(x==1),axis=0)
    for pair in sorted(set(pairs)|set(pairsv)):
        mask=pairs==pair;vmask=pairsv==pair
        if mask.sum()>=80:
            model=DecisionTreeClassifier(max_leaf_nodes=min(18,max(2,int(mask.sum()//90))),min_samples_leaf=24,random_state=55)
            model.fit(x[mask],y[mask])
            t=model.tree_
            desc=describe(t,names,binary)
            tree=dict(fields=names,left=t.children_left.tolist(),right=t.children_right.tolist(),
                      feature=t.feature.tolist(),threshold=t.threshold.tolist(),descriptions=desc)
            trees[pair]=tree
            def prompts(xx):
                return [description(pair,desc[str(n)]) for n in model.apply(xx)] if len(xx) else []
        else:
            def prompts(xx):
                return [description(pair,"Use the better play for the current touch.")]*len(xx)
        for xx,yy,counts in [(x[mask],y[mask],train_counts),(xv[vmask],yv[vmask],valid_counts)]:
            for text,a in zip(prompts(xx),yy):counts[text][ACTION_KEYS[a]]+=1
    prompt=system_prompt(12,"11_vs_11_stochastic",1,TACTICS)
    rng=random.Random(53)
    examples=[]
    for text,counts in train_counts.items():
        size=max(2,round(4096*(.45/len(train_counts)+.55*sum(counts.values())/len(y))))
        examples.extend([[dict(role="system",content=prompt),dict(role="user",content=text),dict(role="assistant",content=k)]
                         for k in rng.choices(list(counts),weights=list(counts.values()),k=size)])
    rng.shuffle(examples)
    def majority(text):
        c=train_counts.get(text)
        return max(c,key=c.get) if c else None
    ceiling=sum(c.get(majority(t),0) for t,c in valid_counts.items())/len(yv)
    in_pair=np.mean([ACTION_KEYS[k] in pair for k,pair in zip(yv,pairsv)])
    save(OUT/"features.json",dict(unordered_choices=dict(scout=scout,trees=trees)))
    (OUT/"tactics.txt").write_text(TACTICS+"\n")
    save(OUT/"examples.json",examples)
    save(OUT/"demonstration-audit.json",dict(train_seeds=SPLIT["training"],corrective_games=24,
         validation_seeds=SPLIT["validation"],training_ticks=len(y),validation_ticks=len(yv),
         candidate_coverage=float(in_pair),description_majority_accuracy=ceiling,validation=valid_counts))
    print(len(train_counts),len(examples),float(in_pair),ceiling)
