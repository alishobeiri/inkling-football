"""Optimize Inkling's two-action receipt policy from independently reacting simulator branches."""
from collections import Counter
import json
from random import Random
import time

from dotenv import load_dotenv
import tinker
from tml_renderers import renderers
import torch

from audit_first_hard_concessions import folders
from collect_reactive_outlets import OUT as FORKS
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from fit_reactive_outlet_policy import ready,shaped
from match_store import load_match,save
from receipt_outlet import SYSTEM,choice
from sampling_protocol import MENU_SUFFIX
from test_receipt_outlet_matches import STUDY,player
from train_action_rank import action_targets
from train_hard_defense_rl import batch_lp,loss,TEMPERATURE

OUT=STUDY/"adapter"


def dataset(group,values):
    items=[]
    for d in folders()[group]:
        for path in sorted(d.glob("match-*.json")):
            g=load_match(path);rows=g["decisions"]
            rs=json.loads((FORKS/group/path.name.replace("match-","seed-")).read_text())["records"]
            for r in rs:
                result=choice(rows,r["tick"],r["usual"],{"variant":"geometry"})
                if not result:continue
                arms={r["usual"]:r["arms"]["usual"],"p":r["arms"]["pass"]}
                rewards=[shaped(a,values) for a in arms.values()]
                items.append(dict(seed=r["seed"],tick=r["tick"],usual=r["usual"],text=result[0],
                                  keys=list(arms),arms=arms,rewards=rewards))
    return items


def encode(r,renderer):
    prompt,targets=action_targets(renderer,SYSTEM.removesuffix(MENU_SUFFIX),r["text"],r["keys"])
    return tinker.Datum(model_input=prompt,loss_fn_inputs=dict(target_tokens=targets,
        weights=torch.zeros_like(targets,dtype=torch.float32),rewards=torch.tensor(r["rewards"])))


def report(rows,logits):
    totals=Counter();ref=Counter()
    for r,lp in zip(rows,logits,strict=True):
        i=int(lp.argmax());k=r["keys"][i]
        for a,index,dst in ((r["arms"][k],i,totals),(r["arms"][r["usual"]],0,ref)):
            dst.update(n=1,gf=a["gf"],ga=a["ga"],own_half_loss=a["own_half_loss"],
                       outlet=a["outlet"],progress=a["progress"],reward=r["rewards"][index],pass_choice=index==1)
        totals["expected"]+=sum(float(p)*v for p,v in zip(torch.softmax(lp/TEMPERATURE,dim=-1),r["rewards"]))
    return dict(greedy=totals,usual=ref)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Start from the incumbent's weights and optimize the expected paired reactive "
        "return of the two actual legal buttons for the geometry menu. Use two epochs, learning rate 0.00008, KL penalty "
        "0.035, temperature 1.7. Hold out training seeds divisible by five for epoch selection. Evaluate the frozen "
        "checkpoint on forty separate archived match seeds. Advance to full matches if it changes choices relative to the "
        "same untrained prompt and gains net goals against that prompt without conceding more than the untrained menu, "
        "or if margin is equal and both return and own-half losses improve. Also report the incumbent that receives no menu."))
    if (OUT/"held.json").exists():return
    load_dotenv(ROOT/".env")
    while not (STUDY/"field-value.json").exists():time.sleep(2)
    values=json.loads((STUDY/"field-value.json").read_text())
    base=ROOT/"runs/tinker-imitation/concession-risk/pass-length/adapter"
    assert (player("usual")/"sampler-checkpoint.txt").read_bytes()==(base/"sampler-checkpoint.txt").read_bytes()
    if not all((OUT/name).is_file() for name in ("training-checkpoint.txt","sampler-checkpoint.txt")):
        with tinker.ServiceClient() as service:
            train_adapter(service,base,values)
    evaluate_saved(base,values)


def train_adapter(service,base,values):
    while not ready("earlier"):time.sleep(2)
    earlier=dataset("earlier",values)
    train=[r for r in earlier if r["seed"]%5 and abs(r["rewards"][1]-r["rewards"][0])>.01]
    val=[r for r in earlier if r["seed"]%5==0]
    client=service.create_training_client_from_state((base/"training-checkpoint.txt").read_text().strip()).result()
    renderer=renderers.Inkling2(effort=0.0)
    encoded=[encode(r,renderer) for r in train];validation=[encode(r,renderer) for r in val]
    priors=batch_lp(client,encoded)
    encoded=[tinker.Datum(model_input=d.model_input,loss_fn_inputs=dict(d.loss_fn_inputs,reference=torch.log_softmax(lp/TEMPERATURE,dim=-1)))
             for d,lp in zip(encoded,priors,strict=True)]
    init=report(val,batch_lp(client,validation))
    metrics=dict(train=len(train),validation=len(val),initial=init,epochs=[])
    rng=Random(62743);best=None;files=None
    for epoch in (1,2):
        order=list(encoded);rng.shuffle(order)
        for i in range(0,len(order),24):
            b=client.forward_backward_custom(order[i:i+24],loss)
            step=client.optim_step(tinker.AdamParams(learning_rate=.00008))
            b.result();step.result()
        res=report(val,batch_lp(client,validation));s=res["greedy"]
        ranking=(s["gf"]-s["ga"],s["reward"],s["expected"])
        metrics["epochs"].append(res)
        if best is None or ranking>best:
            best=ranking
            tag=f"receipt-outlet-rl-{epoch}"
            files=(client.save_state(tag,ttl_seconds=7*86400).result().path,
                   client.save_weights_for_sampler(tag,ttl_seconds=7*86400).result().path)
            metrics["epoch"]=epoch
        save(OUT/"learning.json",metrics)
    for n,path in zip(("training-checkpoint.txt","sampler-checkpoint.txt"),files):
        tmp=OUT/(n+".partial");tmp.write_text(path+"\n");tmp.replace(OUT/n)


def evaluate_saved(base,values):
    while not ready("recent"):time.sleep(2)
    renderer=renderers.Inkling2(effort=0.0)
    recent=dataset("recent",values)
    check=[encode(r,renderer) for r in recent]
    def evaluate(folder):
        with tinker.ServiceClient() as service:
            path=(folder/"training-checkpoint.txt").read_text().strip()
            client=service.create_training_client_from_state(path).result()
            return batch_lp(client,check)
    old_lp=evaluate(base)
    new_lp=evaluate(OUT)
    a=report(recent,old_lp);b=report(recent,new_lp)
    changed=sum(int(x.argmax())!=int(y.argmax()) for x,y in zip(old_lp,new_lp))
    u,v=a["greedy"],b["greedy"];diff=(v["gf"]-v["ga"])-(u["gf"]-u["ga"])
    passed=bool(changed and v["ga"]<=u["ga"] and (diff>0 or
        (diff==0 and v["reward"]>u["reward"] and v["own_half_loss"]<u["own_half_loss"])))
    save(OUT/"held.json",dict(passed=passed,changed=changed,original=a,trained=b))
    print("RL update","held",changed,"changed",u,v,"advance",passed,flush=True)


if __name__=="__main__":main()
