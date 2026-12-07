"""Use actual field measurements to distinguish two unordered, goal-tuned candidate controls."""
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
OUT=RUN/"goal-tuned-pair-distillation"


def read(paths,params):
    xs=[]; choices=[]; pairs=[]; truth=[]
    fields=params["fields"].tolist()
    for path in paths:
        with np.load(path) as arr:
            assert arr["fields"].tolist()==fields
            x=arr["x"];truth.append(arr["y"])
        z=np.clip((x-params["mean"])/params["scale"],-8,8)
        for i in range(3):z=np.maximum(z@params[f"w{i}"]+params[f"b{i}"],0)
        v=z@params["w3"]+params["b3"]
        top=np.argsort(-v,axis=1)[:,:2]
        xs.append(x);choices.append(top[:,0])
        pair=np.sort(top,axis=1)
        pairs.append(pair[:,0]*19+pair[:,1])
    return tuple(np.concatenate(vector) for vector in (xs,choices,pairs,truth))


def fit():
    OUT.mkdir(exist_ok=True)
    info=json.loads((RUN/"scout-corrected-goal-search/features.json").read_text())["demonstration_scout"]
    params=weights(info["path"],info["sha256"])
    split=json.loads((ROOT/"runs/training-reference/tamakeri-medium/imitation-split.json").read_text())
    train=[RUN/"observations"/f"seed-{s}.npz" for s in split["training"]]
    for source in ("corrections","corrections-two"):
        train+=sorted((RUN/source).glob("seed-*.npz"))
    valid=[RUN/"observations"/f"seed-{s}.npz" for s in split["validation"]]
    train_ids={p.stem for p in train}
    assert not train_ids.intersection(p.stem for p in valid) and len(train_ids)==72
    x,y,pairs,_=read(train,params)
    xv,yv,pairsv,reference=read(valid,params)
    fields=params["fields"].tolist();binary=np.all((x==0)|(x==1),axis=0)
    trees={};counts=defaultdict(Counter);validation=defaultdict(Counter);reference_counts=defaultdict(Counter)
    for pair_id in np.union1d(pairs,pairsv):
        pair=ACTION_KEYS[pair_id//19]+ACTION_KEYS[pair_id%19]
        mask=pairs==pair_id;mv=pairsv==pair_id
        tree=None
        if mask.sum()>=48:
            tree=DecisionTreeClassifier(max_leaf_nodes=64,min_samples_leaf=8,criterion="entropy",random_state=55)
            tree.fit(x[mask],y[mask])
            t=tree.tree_
            desc=describe(t,fields,binary,"Field measurements in metres and metres per tick. ")
            trees[pair]=dict(fields=fields,feature=t.feature.tolist(),threshold=t.threshold.tolist(),
                            left=t.children_left.tolist(),right=t.children_right.tolist(),descriptions=desc)
        for mat,targets,seen,reference_labels in ((x[mask],y[mask],counts,None),
                                                  (xv[mv],yv[mv],validation,reference[mv])):
            if not len(mat):continue
            phrases=([description(pair,desc[str(n)]) for n in tree.apply(mat)] if tree else
                     [description(pair,"Use the better play for the current touch.")]*len(mat))
            for i,(text,k) in enumerate(zip(phrases,targets)):
                seen[text][ACTION_KEYS[k]]+=1
                if reference_labels is not None:reference_counts[text][ACTION_KEYS[reference_labels[i]]]+=1
    modal={text:group.most_common(1)[0][0] for text,group in counts.items()}
    ceiling=sum(row.get(modal.get(text),0) for text,row in validation.items())/len(yv)
    save(OUT/"features.json",dict(unordered_choices=dict(scout=info,trees=trees)))
    (OUT/"tactics.txt").write_text(TACTICS+"\n")
    prompt=system_prompt(12,"11_vs_11_stochastic",1,TACTICS)
    rng=random.Random(412)
    examples=[]
    # Repeated samples train ambiguous positions as a conditional action distribution.
    for text,group in counts.items():
        n=round(16384*(.50/len(counts)+.50*sum(group.values())/len(y)))
        for k in rng.choices(list(group),weights=list(group.values()),k=max(1,n)):
            examples.append([dict(role="system",content=prompt),dict(role="user",content=text),dict(role="assistant",content=k)])
    rng.shuffle(examples)
    save(OUT/"examples.json",examples)
    save(OUT/"modal.json",modal)
    save(OUT/"demonstration-audit.json",dict(training_seeds=sorted(train_ids),validation_seeds=split["validation"],
         training_ticks=len(y),validation_ticks=len(yv),distinct_descriptions=len(counts),top_action_agreement=ceiling,
         target="Goal-tuned scout's native button; presented candidates are fixed-order and include no rank or scores.",
         validation=validation,reference_buttons=reference_counts))
    print(len(examples),"training examples",len(counts),"field descriptions",ceiling,"held-out action agreement",flush=True)


if __name__=="__main__":fit()
