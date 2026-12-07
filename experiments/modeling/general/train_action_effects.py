"""Teach Inkling to choose a native key from football effects without displaying an action preference."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from action_effect_context import TACTICS,describe
from demonstration_scout import weights
from match_store import save
from player_context import ACTION_KEYS,system_prompt

RUN=ROOT/"runs/tinker-imitation";OUT=RUN/"action-effects";BASE=RUN/"scout-corrected-goal-search"
START=RUN/"goal-tuned-pair-distillation/resumable"


def collect():
    OUT.mkdir(exist_ok=True)
    split=json.loads((RUN/"spatial-scout/design.json").read_text())
    cfg=json.loads((BASE/"features.json").read_text());cfg["action_effects"]=True
    info=cfg["demonstration_scout"];w=weights(info["path"],info["sha256"])
    (OUT/"tactics.txt").write_text(TACTICS+"\n");save(OUT/"features.json",cfg)
    data={};report={}
    for group in ("train","tune","test"):
        counts=defaultdict(Counter);stats=Counter()
        for seed in split[group]:
            src=RUN/split["source"][str(seed)]/f"seed-{seed}.npz"
            with np.load(src) as a:
                x=a["x"];y=a["y"];fields=a["fields"].tolist()
            assert fields==w["fields"].tolist()
            z=np.clip((x-w["mean"])/w["scale"],-8,8)
            for i in range(3):z=np.maximum(0,z@w[f"w{i}"]+w[f"b{i}"])
            ranks=np.argsort(z@w["w3"]+w["b3"],axis=1)[:,::-1][:,:2]
            for f,label,rank in zip(x,y,ranks):
                pair=sorted(rank)
                text=describe(dict(zip(fields,f.tolist())),[ACTION_KEYS[k] for k in pair])
                counts[text][ACTION_KEYS[label]]+=1
                stats["ticks"]+=1;stats["teacher_in_pair"]+=int(label in pair)
                stats["first_displayed_matches"]+=int(label==pair[0])
                stats["undisclosed_scout_favorite_matches"]+=int(label==rank[0])
        data[group]=dict(counts)
        report[group]=dict(**stats,distinct=len(counts),seeds=split[group])
    mode={s:counts.most_common(1)[0][0] for s,counts in data["train"].items()}
    for group in ("tune","test"):
        subset=[(s,c) for s,c in data[group].items() if s in mode]
        report[group]["seen_ticks"]=sum(sum(c.values()) for s,c in subset)
        report[group]["seen_demonstrated_button_matches"]=sum(c[mode[s]] for s,c in subset)
    save(OUT/"distributions.json",data);save(OUT/"data-audit.json",report)
    print("Unordered action effects",[(k,v["ticks"],v["distinct"]) for k,v in report.items()],flush=True)


def train():
    import tinker,torch
    from dotenv import load_dotenv
    from tml_renderers import renderers
    from train_action_rank import action_targets
    if (OUT/"sampler-checkpoint.txt").exists():
        raise ValueError("Action-effects sampler already trained")
    load_dotenv(ROOT/".env")
    groups=json.loads((OUT/"distributions.json").read_text())
    service=tinker.ServiceClient()
    client=service.create_training_client_from_state((START/"training-checkpoint.txt").read_text().strip()).result()
    system=system_prompt(12,"11_vs_11_stochastic",1,TACTICS)
    renderer=renderers.Inkling2(effort=0.0);rng=random.Random(12141)
    def datum(text,group):
        prompt,targets=action_targets(renderer,system,text,ACTION_KEYS)
        ws=torch.zeros_like(targets,dtype=torch.float32)
        counts=groups[group][text];n=sum(counts.values())
        ws[-1]=torch.tensor([counts.get(k,0)/n for k in ACTION_KEYS])
        return tinker.Datum(model_input=prompt,loss_fn_inputs={"target_tokens":targets,"weights":ws})
    # Sample descriptions with tempered frequency to cover the rarer passes and defensive controls.
    names=list(groups["train"])
    freqs=[sum(groups["train"][s].values())**.57 for s in names]
    names=rng.choices(names,weights=freqs,k=4096)
    distinct={s:datum(s,"train") for s in set(names)}
    # Draw held-out frames uniformly; collapse repeated text only to reduce remote requests.
    def assessment(group):
        texts=list(groups[group]);counts=Counter(rng.choices(texts,weights=[sum(groups[group][s].values()) for s in texts],k=768))
        return [(s,datum(s,group),n) for s,n in counts.items()]
    tests={g:assessment(g) for g in ("tune","test")}
    def evaluate(records,group):
        correct=total=0
        for i in range(0,len(records),32):
            batch=records[i:i+32]
            reply=client.forward([a for _,a,_ in batch],"cross_entropy").result()
            for (s,_,n),out in zip(batch,reply.loss_fn_outputs):
                k=ACTION_KEYS[int(out["logprobs"].to_torch()[-1].argmax())]
                ds=groups[group][s];correct+=n*ds.get(k,0)/sum(ds.values());total+=n
        return correct/total
    before=evaluate(tests["tune"],"tune")
    for i in range(0,len(names),32):
        batch=[distinct[s] for s in names[i:i+32]]
        forward=client.forward_backward(batch,"cross_entropy")
        update=client.optim_step(tinker.AdamParams(learning_rate=.00012))
        forward.result();update.result()
        if (i+32)%512==0:print("Trained",i+32,"examples",flush=True)
    valid=evaluate(tests["tune"],"tune");heldout=evaluate(tests["test"],"test")
    for kind,res in (("training",client.save_state("action-effects",ttl_seconds=604800).result()),
                     ("sampler",client.save_weights_for_sampler("action-effects",ttl_seconds=604800).result())):
        (OUT/f"{kind}-checkpoint.txt").write_text(res.path+"\n")
    save(OUT/"hosted-validation.json",dict(before_tune=before,after_tune=valid,after_test=heldout,
        examples=len(names),distinct_training_prompts=len(distinct),assessment_frames_per_split=768,
        target="Recorded TamakEri button on the actual state. All 19 single-token controls receive training probability. The displayed pair is always in fixed native order."))
    print("Hosted button agreement",before,valid,heldout,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--train"]:
        train()
    else:
        collect()
