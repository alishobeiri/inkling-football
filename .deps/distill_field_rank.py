"""Transfer the goal-tuned scout's training-time action distribution into Inkling on field-only prompts."""
import json
from pathlib import Path
import random
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bearing_context import bearings
from demonstration_scout import weights
from match_store import save
from player_context import ACTION_KEYS,system_prompt

RUN=ROOT/"runs/tinker-imitation"
FIELD=RUN/"field-bearings-512"
OUT=RUN/"field-rank-distillation"


def generate():
    OUT.mkdir(exist_ok=True)
    tree=json.loads((FIELD/"features.json").read_text())["football_bearings"]
    info=json.loads((RUN/"scout-corrected-goal-search/features.json").read_text())["demonstration_scout"]
    scout=weights(info["path"],info["sha256"])
    split=json.loads((ROOT/"runs/training-reference/tamakeri-medium/imitation-split.json").read_text())
    children=np.array(tree["left"]);right=np.array(tree["right"])
    feature=np.array(tree["feature"]);threshold=np.array(tree["threshold"])
    paths={name:[RUN/"observations"/f"seed-{s}.npz" for s in split[name]] for name in ("training","validation")}
    for source in ("corrections","corrections-two"):
        ids=json.loads((RUN/source/"design.json").read_text())["seeds"]
        paths["training"] += [RUN/source/f"seed-{seed}.npz" for seed in ids]
    data={}
    for name,files in paths.items():
        mass=np.zeros((len(children),len(ACTION_KEYS))); counts=np.zeros(len(children),dtype=int)
        demonstrated=np.zeros_like(mass,dtype=int)
        for path in files:
            with np.load(path) as arr:
                x=arr["x"];names=arr["fields"].tolist();actions=arr["y"]
            assert names==scout["fields"].tolist()
            z=np.clip((x-scout["mean"])/scout["scale"],-8,8)
            for i in range(3):z=np.maximum(z@scout[f"w{i}"]+scout[f"b{i}"],0)
            logits=z@scout["w3"]+scout["b3"]
            prop=np.exp(logits-logits.max(axis=1,keepdims=True));prop/=prop.sum(axis=1,keepdims=True)
            matrix=np.empty((len(x),len(tree["fields"])))
            for i,row in enumerate(x):
                f=bearings(dict(zip(names,row.tolist())))
                assert list(f)==tree["fields"]
                matrix[i]=list(f.values())
            node=np.zeros(len(x),dtype=int)
            while True:
                idx=np.flatnonzero(children[node]>=0)
                if not len(idx):break
                n=node[idx]
                node[idx]=np.where(matrix[idx,feature[n]]<=threshold[n],children[n],right[n])
            np.add.at(mass,node,prop);np.add.at(counts,node,1);np.add.at(demonstrated,(node,actions),1)
        data[name]={str(n):dict(count=int(counts[n]),distribution=(mass[n]/counts[n]).tolist(),
                            teacher_buttons=demonstrated[n].tolist()) for n in np.flatnonzero(counts)}
    save(OUT/"distributions.json",dict(scout=info,splits={k:[int(p.stem[5:]) for p in v] for k,v in paths.items()},
                                       groups=data))
    for name in ("features.json","tactics.txt"):shutil.copyfile(FIELD/name,OUT/name)
    # The local diagnostic benchmarks the best possible lookup of the training distributions.
    save(OUT/"leaf-audit.json",dict(training={n:dict(zip(ACTION_KEYS,r["distribution"]))
         for n,r in data["training"].items()}))
    print("Field-only descriptions",len(data["training"]),"training ticks",sum(r["count"] for r in data["training"].values()),flush=True)


def train():
    import tinker,torch
    from dotenv import load_dotenv
    from tml_renderers import renderers
    from train_action_rank import action_targets
    from train_tinker import MODEL
    groups=json.loads((OUT/"distributions.json").read_text())["groups"]
    texts=json.loads((OUT/"features.json").read_text())["football_bearings"]["descriptions"]
    system=system_prompt(12,"11_vs_11_stochastic",1,(OUT/"tactics.txt").read_text().strip())
    rend=renderers.Inkling2(effort=0.0)
    keys=list(groups["training"])
    scale=np.sqrt([groups["training"][n]["count"] for n in keys]);scale/=scale.mean()
    items=[]
    for n,w in zip(keys,scale):
        inp,targets=action_targets(rend,system,texts[n],ACTION_KEYS)
        weight=torch.zeros_like(targets,dtype=torch.float32)
        weight[-1]=float(w)*torch.tensor(groups["training"][n]["distribution"])
        items.append(tinker.Datum(model_input=inp,loss_fn_inputs={"target_tokens":targets,"weights":weight}))
    load_dotenv(ROOT/".env");service=tinker.ServiceClient()
    client=service.create_lora_training_client(base_model=MODEL,rank=8,seed=85).result()
    def evaluate():
        match=total=0
        for i in range(0,len(items),24):
            outputs=client.forward(items[i:i+24],"cross_entropy").result().loss_fn_outputs
            for n,rec in zip(keys[i:i+24],outputs,strict=True):
                row=groups["validation"].get(n)
                if row:
                    button=int(rec["logprobs"].to_torch()[-1].argmax())
                    total+=row["count"];match+=row["teacher_buttons"][button]
        return dict(matched=int(match),total=total,accuracy=match/total)
    initial=evaluate()
    rng=random.Random(153)
    for epoch in range(4):
        order=items.copy();rng.shuffle(order)
        for i in range(0,len(order),32):
            fw=client.forward_backward(order[i:i+32],"cross_entropy")
            op=client.optim_step(tinker.AdamParams(learning_rate=.0001))
            fw.result();op.result()
        print("Finished distribution epoch",epoch+1,flush=True)
    actual=evaluate()
    save(OUT/"hosted-validation.json",dict(before=initial,after=actual))
    for filename,result in [("training",client.save_state("field-rank",ttl_seconds=604800).result()),
                            ("sampler",client.save_weights_for_sampler("field-rank",ttl_seconds=604800).result())]:
        (OUT/f"{filename}-checkpoint.txt").write_text(result.path+"\n")
    print("Held-out demonstrated button",initial,actual,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--train"]:
        if (OUT/"sampler-checkpoint.txt").exists():raise ValueError("Already trained")
        train()
    else:
        generate()
