"""Encode the reference's recorded native decisions, fit field descriptions, and export action examples."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import TACTICS, measurements
from match_store import save
from player_context import ACTION_KEYS, system_prompt

SOURCE = ROOT/"runs/training-reference/tamakeri-medium"
RUN = ROOT/"runs/tinker-imitation"
SPLIT = json.loads((SOURCE/"imitation-split.json").read_text())
SCENARIO = "11_vs_11_stochastic"


def extract(seed):
    from evaluate_inkling import simulator_slot
    from football_loop import football, state
    target = RUN/"observations"/f"seed-{seed}.npz"
    if target.exists():
        return
    recorded = json.loads((SOURCE/f"seed-{seed}.json").read_text())
    data = []
    history = []
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs = env.reset()[0]
            for tick,action in enumerate(recorded["actions"]):
                s = state(obs,12,{"demonstration_context":True})
                features = measurements(s,history)
                data.append(list(features.values()))
                history = (history+[dict(state=s,reply=ACTION_KEYS[action])])[-4:]
                batch,_,done,_ = env.step(action)
                obs = batch[0]
                assert done==(tick==3000)
            assert list(obs["score"])==recorded["score"]
        finally:
            env.close()
    temp = target.with_suffix(".pending.npz")
    np.savez_compressed(temp,x=np.asarray(data,dtype=np.float32),y=np.array(recorded["actions"],dtype=np.int8),
                        fields=np.array(list(features)))
    temp.replace(target)
    print("Replayed",seed,recorded["score"],flush=True)


def describe(tree, names, binary, prefix="Current field conditions (metres and metres per tick). "):
    descriptions = {}
    def visit(n,bounds):
        f = tree.feature[n]
        if f < 0:
            clauses = []
            for j,(lo,hi) in bounds.items():
                name = names[j]
                if binary[j]:
                    clauses.append(f"{name} {'yes' if lo is not None else 'no'}")
                elif lo is None:
                    clauses.append(f"{name} <= {hi:g}")
                elif hi is None:
                    clauses.append(f"{name} > {lo:g}")
                else:
                    clauses.append(f"{lo:g} < {name} <= {hi:g}")
            descriptions[str(n)] = prefix + ", ".join(clauses) + ". Choose a key." if clauses else "Choose a key."
            return
        threshold = round(float(tree.threshold[n]),4)
        lo,hi=bounds.get(f,(None,None))
        visit(tree.children_left[n],{**bounds,f:(lo,threshold)})
        visit(tree.children_right[n],{**bounds,f:(threshold,hi)})
    visit(0,{})
    if len(set(descriptions.values()))!=len(descriptions):
        raise ValueError("Field descriptions collide")
    return descriptions


def fit(count,examples,use_bearings=False):
    from sklearn.tree import DecisionTreeClassifier
    model_dir = RUN/(f"field-bearings-{count}" if use_bearings else f"tree-{count}")
    model_dir.mkdir(exist_ok=True)
    def load(paths):
        xs=[];ys=[];names=None
        for path in paths:
            with np.load(path) as b:
                fields=b["fields"].tolist()
                assert names is None or fields==names
                names=fields
                xs.append(b["x"]);ys.append(b["y"])
        x=np.concatenate(xs)
        if use_bearings:
            from bearing_context import bearings
            extended=list(bearings(dict(zip(names,x[0].tolist()))))
            matrix=np.empty((len(x),len(extended)),dtype=np.float32)
            for i,row in enumerate(x):
                matrix[i]=list(bearings(dict(zip(names,row.tolist()))).values())
            x,names=matrix,extended
        return x,np.concatenate(ys),names
    def original(seeds):
        return [RUN/"observations"/f"seed-{s}.npz" for s in seeds]
    training=original(SPLIT["training"])
    if use_bearings:
        design=json.loads((RUN/"corrections/design.json").read_text())
        training += [RUN/"corrections"/f"seed-{s}.npz" for s in design["seeds"]]
    x,y,names=load(training)
    xv,yv,_=load(original(SPLIT["validation"]))
    model = DecisionTreeClassifier(max_leaf_nodes=count,min_samples_leaf=12,random_state=37)
    model.fit(x,y)
    t=model.tree_
    binary= np.all((x==0)|(x==1),axis=0)
    descriptors=describe(t,names,binary,"Field measurements. " ) if use_bearings else describe(t,names,binary)
    config=dict(fields=names,left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),
                threshold=t.threshold.tolist(),descriptions=descriptors)
    save(model_dir/"features.json",{"football_bearings" if use_bearings else "demonstration_context":config})
    tactics=TACTICS
    if use_bearings:
        tactics+=" Distances use metres. Forward and downward bearing components range from -1 to +1. A negative forward component points toward our goal. A negative downward component points up the pitch diagram."
    (model_dir/"tactics.txt").write_text(tactics+"\n")
    prompt=system_prompt(12,SCENARIO,1,tactics)
    def collect(x,y):
        groups=defaultdict(Counter)
        for node,action in zip(model.apply(x),y):
            groups[int(node)][ACTION_KEYS[action]]+=1
        return groups
    groups=collect(x,y)
    valid=collect(xv,yv)
    rng=random.Random(172)
    records=[]
    # Give every encountered football situation training coverage. Labels remain actual demonstrated keys.
    for n,counts in groups.items():
        size=max(3,round(examples*(.5/len(groups)+.5*sum(counts.values())/len(y))))
        labels=rng.choices(list(counts),weights=list(counts.values()),k=size)
        records.extend([[dict(role="system",content=prompt),dict(role="user",content=config["descriptions"][str(n)]),
                         dict(role="assistant",content=k)] for k in labels])
    rng.shuffle(records)
    save(model_dir/"examples.json",records)
    save(model_dir/"leaf-audit.json",dict(training=groups,validation=valid,training_seeds=[int(p.stem[5:]) for p in training],
        validation_seeds=SPLIT["validation"],training_ticks=len(y),validation_ticks=len(yv),
        training_accuracy=model.score(x,y),validation_accuracy=model.score(xv,yv)))
    print(count,len(records),model.score(x,y),model.score(xv,yv),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--extract",action="store_true")
    p.add_argument("--leaves",type=int,nargs="+",default=[192,768])
    p.add_argument("--examples",type=int,default=2048)
    p.add_argument("--bearings",action="store_true")
    a=p.parse_args()
    if a.extract:
        (RUN/"observations").mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(max_workers=5) as pool:
            list(pool.map(extract,SPLIT["training"]+SPLIT["validation"]))
    else:
        for count in a.leaves:
            fit(count,a.examples,a.bearings)
