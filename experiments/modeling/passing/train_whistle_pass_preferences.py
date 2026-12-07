"""Train Inkling's action ranking from paired final scores rather than a teacher's button."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import numpy as np
from dotenv import load_dotenv
import tinker
import torch
from tml_renderers import renderers

from audit_pre_receipt_motion import groups
from coach_forward_lofts import wording
from collect_forward_pass_returns import OUT as EXTRA
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from finish_forward_pass_returns import OUT as RUN
from match_store import load_match,save
from play_crowded_warning import read
from rank_passes_at_full_time import WEIGHTS,improves,metrics,outcomes
from sampling_protocol import MENU_SUFFIX
from train_crowded_run_rl import BASE,encode
from train_hard_defense_rl import batch_lp

OUT=RUN/"paired-preference-adapter"
SYSTEM=("You are @ in a hard 11-a-side match. Compare the path ahead with the available forward pass. "
        "Choose one native button to improve the final score and protect the clean sheet."+MENU_SUFFIX)


def files(group):
    gs=groups();split=read(EXTRA/"design.json")
    if group=="held":return [("second",p) for p in gs["second"]]
    if group=="replication":return [("random",p) for p in gs["random"] if p.name in split["holdout"]]
    ref={"train":"screen","tune":"first"}[group]
    return [(ref,p) for p in gs[ref]]+[("random",p) for p in gs["random"] if p.name in split[group]]


def records(group):
    rows=[]
    for stage,p in files(group):
        assert (p.parent/"sampler-checkpoint.txt").read_bytes()==(BASE/"sampler-checkpoint.txt").read_bytes()
        cases=read(RUN/stage/p.name.replace("match-","seed-"))["records"]
        if not cases:continue
        game=load_match(p);trace=game["decisions"]
        for r in cases:
            t=r["tick"];diff=outcomes(r["loft"])-outcomes(r["current"])
            text=f"Match minute {min(89,int(90*t/3000))}. "+wording(trace,t)
            rows.append(dict(seed=r["seed"],tick=t,text=text,keys=["6","h"],delta=diff.tolist(),rewards=[0.,float(diff@WEIGHTS)],
                loss_delta=int(r["short"]["read"]["own_half_loss"])-int(r["short"]["current"]["own_half_loss"])))
    return rows


def objective(batch,logprobs):
    losses=[]
    for datum,scores in zip(batch,logprobs,strict=True):
        pref,weight=datum.loss_fn_inputs["preference"].to_torch()
        initial=datum.loss_fn_inputs["initial_margin"].to_torch()[0]
        difference=(scores[-1,1]-scores[-1,0])-initial
        losses.append(weight*torch.nn.functional.softplus(-.5*pref*difference)+.01*difference.square())
    value=torch.stack(losses).mean()
    return value,{"paired_preference_loss":float(value.detach())}


def train():
    rows=records("train");val=records("tune");counts=Counter(r["seed"] for r in rows)
    useful=[r for r in rows if abs(r["rewards"][1])>=.74]
    renderer=renderers.Inkling2(effort=0.0);trainset=[encode(r,renderer,SYSTEM) for r in useful]
    tune=[encode(r,renderer,SYSTEM) for r in val];rng=Random(416715)
    with tinker.ServiceClient() as service:
        client=service.create_training_client_from_state((BASE/"training-checkpoint.txt").read_text().strip()).result()
        prior=batch_lp(client,trainset);data=[]
        for d,r,lp in zip(trainset,useful,prior,strict=True):
            v=r["rewards"][1];w=min(abs(v),3.)/counts[r["seed"]]
            data.append(tinker.Datum(model_input=d.model_input,loss_fn_inputs=dict(d.loss_fn_inputs,
                preference=torch.tensor([float(np.sign(v)),w],dtype=torch.float32),
                initial_margin=(lp[1]-lp[0]).reshape(1))))
        def validate():return metrics(val,[int(x.argmax()) for x in batch_lp(client,tune)])
        def rank(s):
            delta=s["change"]
            return improves(s),s["utility_per_fixture"],-delta["goals_against"],delta["clean_win"]
        initial=validate();best=rank(initial);selected=(BASE/"sampler-checkpoint.txt").read_text().strip()
        out=dict(n=len(rows),informative=len(data),preference_counts=Counter("loft" if r["rewards"][1]>0 else "carry" for r in useful),initial=initial,epochs=[],selected=0)
        for epoch in (1,2):
            rng.shuffle(data)
            for i in range(0,len(data),20):
                fw=client.forward_backward_custom(data[i:i+20],objective);op=client.optim_step(tinker.AdamParams(learning_rate=.00005))
                fw.result();op.result()
            s=validate();out["epochs"].append(s)
            if rank(s)>best:
                best=rank(s);out["selected"]=epoch
                selected=client.save_weights_for_sampler(f"paired-final-football-{epoch}",ttl_seconds=7*86400).result().path
            print("Epoch",epoch,s,flush=True)
        save(OUT/"learning.json",out);(OUT/"sampler-checkpoint.txt").write_text(selected+"\n")


def served(rows,cp):
    cache=DecisionCache(CACHE,"",cp)
    try:
        with ThreadPoolExecutor(6) as pool:return list(pool.map(lambda r:r["keys"].index(cache.choose(r["text"],SYSTEM)),rows))
    finally:cache.db.close()


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=SYSTEM,method="Train paired logistic preferences from full-time goal difference, clean wins and wins. No teacher labels or decision-time future features. Weight each informative preference by capped reward difference divided by the number of opportunities in its fixture; anchor changes to initial two-button log odds. Rank initial and both training epochs on the separate tuning full-time outcomes. Compare actual sampled one-token commands on the 40 student-evaluation fixtures and the independently allocated 20-fixture replication. A candidate has to improve clean wins or goals against and preserve wins and net goals in both before full-match evaluation."))
    if "--design" in sys.argv:return
    load_dotenv(ROOT/".env")
    if not (OUT/"sampler-checkpoint.txt").is_file():train()
    if "--train-only" in sys.argv:return
    for group in ("held","replication"):
        rows=records(group);base=served(rows,(BASE/"sampler-checkpoint.txt").read_text().strip())
        selected=served(rows,(OUT/"sampler-checkpoint.txt").read_text().strip())
        old,new=metrics(rows,base),metrics(rows,selected)
        changed=sum(a!=b for a,b in zip(base,selected,strict=True))
        delta={k:new["change"][k]-old["change"][k] for k in old["change"]}
        passed=bool(improves(new) and changed and delta["goals_against"]<=0 and delta["clean_win"]>=0 and
                    delta["win"]>=0 and delta["goals_for"]-delta["goals_against"]>=0 and
                    (delta["clean_win"]>0 or delta["goals_against"]<0))
        report=dict(base_text=old,chosen=new,changed=changed,relative_to_untrained=delta,passed=passed,
                    replies=[dict(seed=r["seed"],tick=r["tick"],key=r["keys"][k]) for r,k in zip(rows,selected,strict=True)])
        save(OUT/(group+".json"),report);print(group,new,report["passed"],flush=True)


if __name__=="__main__":main()
