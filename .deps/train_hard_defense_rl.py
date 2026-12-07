"""Optimize the expected native-simulator return of Inkling's one-token defensive action."""
from collections import Counter
import json
import random
import time

from dotenv import load_dotenv
import tinker
from tml_renderers import renderers
import torch

from collect_hard_defense_rl import BASE,OUT,files
from compare_dribble_pursuit import ROOT
from hard_defense_rl import SYSTEM
from match_store import save
from sampling_protocol import MENU_SUFFIX
from train_action_rank import action_targets

ADAPTER=OUT/"adapter"
EPOCHS=3
BATCH=20
TEMPERATURE=1.7
KL=.035


def batch_lp(client, items):
    out=[]
    for start in range(0,len(items),24):
        pack=[tinker.Datum(model_input=d.model_input,loss_fn_inputs={k:d.loss_fn_inputs[k]
              for k in ("target_tokens","weights")}) for d in items[start:start+24]]
        response=client.forward(pack,"cross_entropy").result()
        out.extend(x["logprobs"].to_torch()[-1].detach().float() for x in response.loss_fn_outputs)
    return out


def datum(renderer,r):
    keys=list(r["outcomes"])
    prompt,targets=action_targets(renderer,SYSTEM.removesuffix(MENU_SUFFIX),r["text"],keys)
    return tinker.Datum(model_input=prompt,loss_fn_inputs={"target_tokens":targets,
               "weights":torch.zeros_like(targets,dtype=torch.float32),
               "rewards":torch.tensor([r["outcomes"][k]["reward"] for k in keys])})


def loss(batch,logprobs):
    losses=[]
    for d,lp in zip(batch,logprobs,strict=True):
        reward=d.loss_fn_inputs["rewards"].to_torch()
        prior=d.loss_fn_inputs["reference"].to_torch()
        logp=torch.log_softmax(lp[-1]/TEMPERATURE,dim=-1)
        p=logp.exp()
        losses.append(-(p*(reward-reward.mean())).sum()+KL*(p*(logp-prior)).sum())
    value=torch.stack(losses).mean()
    return value,{"negative_regularized_return":float(value.detach())}


def score(rows,scores):
    totals=Counter();usual=Counter();expected=0.
    for row,lp in zip(rows,scores,strict=True):
        keys=list(row["outcomes"]);key=keys[int(lp.argmax())]
        for stats,k in ((totals,key),(usual,row["usual"])):
            a=row["outcomes"][k]
            for v in ("reward","gf","ga","secure"):stats[v]+=a[v]
        expected+=sum(float(w)*a["reward"] for w,a in zip(torch.softmax(lp/TEMPERATURE,dim=-1),row["outcomes"].values(),strict=True))
    return dict(n=len(rows),greedy=dict(totals),archived=dict(usual),expected_mean=expected/len(rows))


def main():
    ADAPTER.mkdir(exist_ok=True)
    if (ADAPTER/"sampler-checkpoint.txt").is_file():
        return
    load_dotenv(ROOT/".env")
    checkpoint=ROOT/"runs/tinker-imitation/concession-risk/pass-length/adapter"
    assert (BASE/"sampler-checkpoint.txt").read_bytes()==(checkpoint/"sampler-checkpoint.txt").read_bytes()
    client=tinker.ServiceClient().create_training_client_from_state((checkpoint/"training-checkpoint.txt").read_text().strip()).result()
    renderer=renderers.Inkling2(effort=0.0)
    print("Loaded the incumbent weights",flush=True)
    groups=files()
    for _ in range(300):
        if all((OUT/g/p.name).is_file() for g,paths in groups.items() for p in paths):break
        time.sleep(3)
    else:raise RuntimeError("Missing hard rollout data")
    rows={g:[r for p in paths for r in json.loads((OUT/g/p.name).read_text())] for g,paths in groups.items()}
    train_all=len(rows["train"])
    rows["train"]=[r for r in rows["train"] if max(a["reward"] for a in r["outcomes"].values())-
                   min(a["reward"] for a in r["outcomes"].values())>=.025]
    assert rows["train"] and rows["validation"]
    items={g:[datum(renderer,r) for r in rs] for g,rs in rows.items()}
    metrics={"training_openings":train_all,"informative_training_openings":len(rows["train"]),"epochs":[],
             "optimizer":{"epochs":EPOCHS,"batch":BATCH,"lr":.00012,"temperature":TEMPERATURE,"kl":KL}}
    for g,ds in items.items():
        initial=batch_lp(client,ds)
        metrics.setdefault("initial",{})[g]=score(rows[g],initial)
        if g=="train":
            items[g]=[tinker.Datum(model_input=d.model_input,loss_fn_inputs=dict(d.loss_fn_inputs,
                       reference=torch.log_softmax(lp/TEMPERATURE,dim=-1))) for d,lp in zip(ds,initial,strict=True)]
    save(ADAPTER/"learning.json",metrics)
    print("Training games, decisions, validation",len(groups["train"]),len(items["train"]),len(items["validation"]),flush=True)
    rng=random.Random(91743);best=None;best_files=None
    for epoch in range(EPOCHS):
        order=list(items["train"]);rng.shuffle(order)
        for i in range(0,len(order),BATCH):
            backward=client.forward_backward_custom(order[i:i+BATCH],loss)
            step=client.optim_step(tinker.AdamParams(learning_rate=.00012))
            backward.result();step.result()
        val=score(rows["validation"],batch_lp(client,items["validation"]))
        metrics["epochs"].append(val)
        # Select the best trained epoch on disjoint validation matches, then reserve fresh matches for final evaluation.
        rank=(val["greedy"]["gf"]-val["greedy"]["ga"],val["greedy"]["reward"],val["expected_mean"])
        if best is None or rank>best:
            best=rank
            tag=f"hard-defensive-rl-{epoch+1}"
            a=client.save_state(tag,ttl_seconds=7*24*3600).result()
            b=client.save_weights_for_sampler(tag,ttl_seconds=7*24*3600).result()
            best_files=a.path,b.path;metrics["selected_epoch"]=epoch+1
        save(ADAPTER/"learning.json",metrics)
        print("Epoch",epoch+1,val,flush=True)
    for name,data in zip(("training-checkpoint.txt","sampler-checkpoint.txt"),best_files,strict=True):
        tmp=ADAPTER/(name+".partial")
        tmp.write_text(data+"\n");tmp.replace(ADAPTER/name)
    print("Saved trained defensive specialist",flush=True)


if __name__=="__main__":main()
