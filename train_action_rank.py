"""Teach Inkling to rank native buttons using goal differences from same-position replays."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import random
import shutil
import time

from dotenv import load_dotenv
import tinker
from tml_renderers import renderers
import torch

from live_field_context import TACTICS
from match_store import save
from player_context import ACTION_KEYS,system_prompt
from train_tinker import MODEL,action_datum

ROOT=Path(__file__).resolve().parent


def load_positions(folder,seeds,text_key="text"):
    rows=[]
    for seed in seeds:
        for row in json.loads((folder/f"seed-{seed}.json").read_text()):
            assert row["seed"]==seed
            gains={key:a-b for key,(a,b) in row["final_scores"].items()}
            if len(set(gains.values()))>1:
                rows.append(dict(row,text=row[text_key]))
    return rows


def load_hosted_branches(folder,seeds,frozen):
    rows=[]
    for seed in seeds:
        game=json.loads((folder/f"seed-{seed}.json").read_text())
        assert game["seed"]==seed and game["policy"]==frozen["policy"]
        for c in game["cases"]:
            prompt=c["prompt"]
            assert c["usual"]==frozen["keys"][prompt] and c["pair"]==frozen["pairs"][prompt]
            a,b=c["pair"]
            scores={k:c["alternatives"][k]["final"] for k in (a,b)}
            gf=scores[a][0]-scores[b][0]
            ga=scores[a][1]-scores[b][1]
            # Only teach comparisons in which at least one goal metric improves and neither worsens.
            if (gf or ga) and gf*ga<=0:
                rows.append(dict(seed=seed,frame=c["frame"],text=prompt,final_scores=scores))
    return rows


def action_targets(renderer,system,text,keys):
    messages=[{"role":"system","content":system},{"role":"user","content":text},
              {"role":"assistant","content":"5"}]
    prompt=action_datum(renderer,messages).model_input
    targets=torch.zeros((len(prompt.to_ints()),len(keys)),dtype=torch.long)
    for i,key in enumerate(keys):
        token=renderer.tokenizer.encode_ordinary(key)
        if len(token)!=1:raise ValueError(f"{key} must be a single action token")
        targets[-1,i]=token[0]
    return prompt,targets


def datum(renderer,system,row):
    keys=[k for k in ACTION_KEYS if k in row["final_scores"]]
    prompt,targets=action_targets(renderer,system,row["text"],keys)
    rewards=[a-b for k in keys for a,b in [row["final_scores"][k]]]
    return tinker.Datum(model_input=prompt,loss_fn_inputs={"target_tokens":targets,
                        "weights":torch.zeros_like(targets,dtype=torch.float32),
                        "outcomes":torch.tensor(rewards,dtype=torch.float32)})


def ranking_loss(batch,logprobs):
    losses=[]
    for item,lp in zip(batch,logprobs,strict=True):
        rewards=item.loss_fn_inputs["outcomes"].to_torch()
        margin=rewards[:,None]-rewards[None,:]
        strict=margin>0
        last=lp[-1]
        difference=(last[:,None]-last[None,:])[strict]
        weight=margin[strict]
        losses.append((torch.nn.functional.softplus(-difference)*weight).sum()/weight.sum())
    loss=torch.stack(losses).mean()
    return loss,{"pair_loss":float(loss.detach())}


def first_choice_loss(batch,logprobs):
    penalties=[]
    for item,lp in zip(batch,logprobs,strict=True):
        rewards=item.loss_fn_inputs["outcomes"].to_torch()
        regret=rewards.max()-rewards
        # Several legal buttons frequently tie for the best final goal margin.
        # Reward any one of them and penalize probability on costlier mistakes.
        log_action_probs=torch.log_softmax(lp[-1]/2,dim=0)
        best_set_loss=-torch.logsumexp(log_action_probs[regret==0],dim=0)
        penalties.append(best_set_loss+(log_action_probs.exp()*regret).sum())
    loss=torch.stack(penalties).mean()
    return loss,{"first_choice_loss":float(loss.detach())}


def evaluate(client,items,rows):
    count=correct=0
    log=[]
    for i in range(0,len(items),24):
        batch=[tinker.Datum(model_input=d.model_input,loss_fn_inputs={
               k:d.loss_fn_inputs[k] for k in ("target_tokens","weights")}) for d in items[i:i+24]]
        out=client.forward(batch,"cross_entropy").result()
        for row,rec in zip(rows[i:i+24],out.loss_fn_outputs,strict=True):
            keys=[k for k in ACTION_KEYS if k in row["final_scores"]]
            lp=rec["logprobs"].to_torch()[-1].tolist()
            rank=sorted(range(len(keys)),key=lambda j:-lp[j])
            gains=[a-b for k in keys for a,b in [row["final_scores"][k]]]
            good=all_pairs=0
            for a,b in combinations(range(len(keys)),2):
                if gains[a]==gains[b]:continue
                all_pairs+=1
                good+=(lp[a]>lp[b])==(gains[a]>gains[b]) if lp[a]!=lp[b] else .5
            count+=all_pairs;correct+=good
            log.append(dict(seed=row["seed"],frame=row["frame"],field=row["text"],
                            ranking=[keys[j] for j in rank],token_logprobs=dict(zip(keys,lp)),
                            final_scores=row["final_scores"],pair_accuracy=good/all_pairs,
                            goal_regret=max(gains)-gains[rank[0]]))
    return dict(positions=len(log),pairs=count,correct=correct,pair_accuracy=correct/count,
                mean_position_accuracy=sum(r["pair_accuracy"] for r in log)/len(log),
                mean_goal_regret=sum(r["goal_regret"] for r in log)/len(log),rankings=log)


def train(a):
    root=a.folder.resolve()
    source=a.data.resolve() if a.data else root
    root.mkdir(exist_ok=True,parents=True)
    design=json.loads((source/"design.json").read_text())
    if root!=source:
        save(root/"design.json",dict(design,source=str(source.relative_to(ROOT)),objective=a.objective))
    assert set(design["training"]).isdisjoint(design["validation"])
    if a.wait:
        paths=[source/f"seed-{s}.json" for s in [*design["training"],*design["validation"]]]
        if a.start:
            paths.append(a.start)
        print("Waiting for the paired outcomes and any starting checkpoint",flush=True)
        while not all(p.is_file() for p in paths):
            time.sleep(3)
    if a.replayed_policy:
        frozen=json.loads((source/"responses.json").read_text())
        rows={s:load_hosted_branches(source,design[s],frozen) for s in ("training","validation")}
    else:
        rows={s:load_positions(source,design[s],"match_text" if a.match_context else "text") for s in ("training","validation")}
    if not all(rows.values()):raise ValueError("No strict goal-difference comparisons in one split")
    if (root/"sampler-checkpoint.txt").exists():raise ValueError("Checkpoint already exists")
    tactics=TACTICS
    if a.replayed_policy:
        tactics=(a.replayed_policy/"tactics.txt").read_text().strip()
        shutil.copyfile(a.replayed_policy/"features.json",root/"features.json")
    elif a.match_context:
        from match_field_context import TACTICS as match_tactics
        tactics=match_tactics
    if not a.replayed_policy:
        save(root/"features.json",dict(live_field="match" if a.match_context else True))
    (root/"tactics.txt").write_text(tactics+"\n")
    system=system_prompt(12,"11_vs_11_stochastic",1,tactics)
    if a.replayed_policy and system!=frozen["system"]:
        raise ValueError("The training prompt differs from the one used by the replayed checkpoint")
    renderer=renderers.Inkling2(effort=0.0)
    data={s:[datum(renderer,system,r) for r in records] for s,records in rows.items()}
    load_dotenv(ROOT/".env")
    service=tinker.ServiceClient()
    client=(service.create_training_client_from_state(a.start.read_text().strip()).result() if a.start else
            service.create_lora_training_client(base_model=MODEL,rank=8,seed=84).result())
    print("Strict positions", {s:len(r) for s,r in rows.items()},flush=True)
    report={"initial":{s:evaluate(client,data[s],rows[s]) for s in data}}
    save(root/"ranking-results.json",report)
    rng=random.Random(630)
    loss_fn=first_choice_loss if a.objective=="first-choice" else ranking_loss
    for epoch in range(a.epochs):
        shuffled=list(data["training"]);rng.shuffle(shuffled)
        for i in range(0,len(shuffled),a.batch):
            fw=client.forward_backward_custom(shuffled[i:i+a.batch],loss_fn)
            opt=client.optim_step(tinker.AdamParams(learning_rate=a.lr))
            result=fw.result();opt.result()
        print("Epoch",epoch+1,"last batch loss",result.metrics.get("pair_loss",result.metrics.get("first_choice_loss")),flush=True)
    report["final"]={s:evaluate(client,data[s],rows[s]) for s in data}
    report["training"]=dict(epochs=a.epochs,batch=a.batch,learning_rate=a.lr,objective=a.objective,
                            initialization=a.start.read_text().strip() if a.start else MODEL)
    save(root/"ranking-results.json",report)
    state=client.save_state("football-rank",ttl_seconds=7*24*3600).result()
    (root/"training-checkpoint.txt").write_text(state.path+"\n")
    sample=client.save_weights_for_sampler("football-rank",ttl_seconds=7*24*3600).result()
    (root/"sampler-checkpoint.txt").write_text(sample.path+"\n")
    print({stage:{s:{k:v for k,v in d.items() if k!="rankings"} for s,d in report[stage].items()}
           for stage in ("initial","final")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    p.add_argument("--data",type=Path,help="Directory of paired replay scores if distinct from the output")
    context=p.add_mutually_exclusive_group()
    context.add_argument("--match-context",action="store_true",help="Include the clock, score, shooting lanes and defensive cover")
    context.add_argument("--replayed-policy",type=Path,help="Preserve the replayed policy's exact action-pair features and prompt")
    p.add_argument("--objective",choices=("pairwise","first-choice"),default="pairwise")
    p.add_argument("--start",type=Path);p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch",type=int,default=8);p.add_argument("--lr",type=float,default=.00008)
    p.add_argument("--wait",action="store_true",help="Start after the concurrently collected match set is complete")
    train(p.parse_args())
